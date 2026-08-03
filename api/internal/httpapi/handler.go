package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"time"

	"github.com/danielmatthewsgrout/piisser/api/internal/config"
	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
	"github.com/danielmatthewsgrout/piisser/api/internal/inference"
	"github.com/danielmatthewsgrout/piisser/api/internal/ingest"
	"github.com/danielmatthewsgrout/piisser/api/internal/ocr"
	"github.com/danielmatthewsgrout/piisser/api/internal/security"
)

type Detector interface {
	Detect(ctx context.Context, input []byte) (domain.Response, error)
}

type ReadinessChecker interface {
	Ready(ctx context.Context) error
}

type handler struct {
	settings  config.Settings
	detector  Detector
	readiness ReadinessChecker
	ocr       ocr.Runner
}

func (h *handler) findASCII(w http.ResponseWriter, r *http.Request) {
	started := time.Now()
	input, err := ingest.ReadASCII(w, r, h.settings.MaxInputBytes, h.settings.MultipartOverheadBytes)
	if err != nil {
		writeProblem(w, mapError(err))
		return
	}
	defer security.Clear(input)

	ctx, cancel := context.WithTimeout(r.Context(), h.settings.InferenceTimeout)
	defer cancel()

	resp, err := h.detector.Detect(ctx, input)
	if err != nil {
		writeProblem(w, mapError(err))
		return
	}

	resp.BytesProcessed = len(input)
	resp.ElapsedTimeMs = time.Since(started).Milliseconds()
	if resp.DetectedEntities == nil {
		resp.DetectedEntities = []domain.DetectedEntity{}
	}

	writeJSON(w, http.StatusOK, resp)
}

func (h *handler) findImage(w http.ResponseWriter, r *http.Request) {
	started := time.Now()
	image, err := ingest.ReadImage(w, r, h.settings.MaxImageBytes, h.settings.MultipartOverheadBytes)
	if err != nil {
		writeProblem(w, mapError(err))
		return
	}
	defer security.Clear(image)

	ocrCtx, cancel := context.WithTimeout(r.Context(), h.settings.OCRTimeout)
	defer cancel()
	ocrResult, err := h.ocr.Run(ocrCtx, image)
	if err != nil {
		writeProblem(w, mapOCRError(err))
		return
	}
	defer security.Clear(ocrResult.Text)

	if !ingest.IsASCII(ocrResult.Text) {
		writeProblem(w, mapError(ingest.ErrUnsupportedASCII))
		return
	}
	if int64(len(ocrResult.Text)) > h.settings.MaxInputBytes {
		writeProblem(w, mapError(ingest.ErrTooLarge))
		return
	}

	detectCtx, cancelDetect := context.WithTimeout(r.Context(), h.settings.InferenceTimeout)
	defer cancelDetect()
	resp, err := h.detector.Detect(detectCtx, ocrResult.Text)
	if err != nil {
		writeProblem(w, mapError(err))
		return
	}

	out := domain.ImageResponse{
		OCRHash:          resp.InputHash,
		BytesProcessed:   len(ocrResult.Text),
		ElapsedTimeMs:    time.Since(started).Milliseconds(),
		DetectedEntities: ocr.MapEntities(ocrResult.Tokens, resp.DetectedEntities),
	}
	if out.DetectedEntities == nil {
		out.DetectedEntities = []domain.ImageDetectedEntity{}
	}
	writeJSON(w, http.StatusOK, out)
}

func (h *handler) live(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
}

func (h *handler) ready(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), time.Second)
	defer cancel()
	if err := h.readiness.Ready(ctx); err != nil {
		writeProblem(w, Problem{
			Type:   "https://piisser.dev/problems/service-unavailable",
			Title:  "Service Unavailable",
			Status: http.StatusServiceUnavailable,
			Detail: "Dependency is not ready.",
		})
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
}

func mapError(err error) Problem {
	switch {
	case errors.Is(err, ingest.ErrMalformed), errors.Is(err, ingest.ErrEmpty):
		return Problem{
			Type:   "https://piisser.dev/problems/bad-request",
			Title:  "Bad Request",
			Status: http.StatusBadRequest,
			Detail: "The multipart request is missing, empty, or malformed.",
		}
	case errors.Is(err, ingest.ErrTooLarge):
		return Problem{
			Type:   "https://piisser.dev/problems/payload-too-large",
			Title:  "Payload Too Large",
			Status: http.StatusRequestEntityTooLarge,
			Detail: "The request exceeds the configured size limit.",
		}
	case errors.Is(err, ingest.ErrUnsupportedMediaType):
		return Problem{
			Type:   "https://piisser.dev/problems/unsupported-media-type",
			Title:  "Unsupported Media Type",
			Status: http.StatusUnsupportedMediaType,
			Detail: "The request or part media type is not supported.",
		}
	case errors.Is(err, ingest.ErrUnsupportedASCII):
		return Problem{
			Type:   "https://piisser.dev/problems/unprocessable-entity",
			Title:  "Unprocessable Entity",
			Status: http.StatusUnprocessableEntity,
			Detail: "The input contains bytes outside the accepted ASCII set.",
		}
	case errors.Is(err, inference.ErrInvalidResponse):
		return Problem{
			Type:   "https://piisser.dev/problems/bad-gateway",
			Title:  "Bad Gateway",
			Status: http.StatusBadGateway,
			Detail: "The inference service returned an invalid response.",
		}
	case errors.Is(err, inference.ErrUnavailable):
		return Problem{
			Type:   "https://piisser.dev/problems/service-unavailable",
			Title:  "Service Unavailable",
			Status: http.StatusServiceUnavailable,
			Detail: "The inference service is unavailable.",
		}
	case errors.Is(err, context.DeadlineExceeded):
		return Problem{
			Type:   "https://piisser.dev/problems/gateway-timeout",
			Title:  "Gateway Timeout",
			Status: http.StatusGatewayTimeout,
			Detail: "The inference service exceeded its deadline.",
		}
	default:
		return Problem{
			Type:   "https://piisser.dev/problems/internal",
			Title:  "Internal Server Error",
			Status: http.StatusInternalServerError,
			Detail: "An unexpected error occurred.",
		}
	}
}

func mapOCRError(err error) Problem {
	switch {
	case errors.Is(err, ocr.ErrUnavailable):
		return Problem{
			Type:   "https://piisser.dev/problems/service-unavailable",
			Title:  "Service Unavailable",
			Status: http.StatusServiceUnavailable,
			Detail: "The OCR service is unavailable.",
		}
	case errors.Is(err, context.DeadlineExceeded):
		return Problem{
			Type:   "https://piisser.dev/problems/gateway-timeout",
			Title:  "Gateway Timeout",
			Status: http.StatusGatewayTimeout,
			Detail: "The OCR service exceeded its deadline.",
		}
	default:
		return mapError(err)
	}
}

func writeProblem(w http.ResponseWriter, problem Problem) {
	w.Header().Set("Content-Type", "application/problem+json")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(problem.Status)
	_ = json.NewEncoder(w).Encode(problem)
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}
