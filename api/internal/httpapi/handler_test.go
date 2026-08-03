package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/textproto"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/danielmatthewsgrout/piisser/api/internal/config"
	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
	"github.com/danielmatthewsgrout/piisser/api/internal/inference"
	"github.com/danielmatthewsgrout/piisser/api/internal/limits"
	"github.com/danielmatthewsgrout/piisser/api/internal/ocr"
)

const privateMarker = "PRIVATE-MARKER-7391"

type stubDetector struct {
	mu       sync.Mutex
	response domain.Response
	err      error
	delay    time.Duration
	entered  chan struct{}
	calls    int
	lastCtx  context.Context
	lastIn   []byte
	retain   bool
	retained []byte
}

func (s *stubDetector) Detect(ctx context.Context, input []byte) (domain.Response, error) {
	s.mu.Lock()
	s.calls++
	s.lastCtx = ctx
	s.lastIn = append([]byte(nil), input...)
	if s.retain {
		s.retained = input
	}
	entered := s.entered
	delay := s.delay
	err := s.err
	resp := s.response
	s.mu.Unlock()
	if entered != nil {
		select {
		case <-entered:
		default:
			close(entered)
		}
	}
	if delay > 0 {
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return domain.Response{}, ctx.Err()
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err != nil {
		return domain.Response{}, err
	}
	if resp.BytesProcessed == 0 {
		resp.BytesProcessed = len(input)
	}
	if resp.DetectedEntities == nil {
		resp.DetectedEntities = []domain.DetectedEntity{}
	}
	return resp, nil
}

type stubReady struct {
	err error
}

func (s stubReady) Ready(context.Context) error { return s.err }

type stubOCR struct {
	result ocr.Result
	err    error
}

func (s stubOCR) Run(context.Context, []byte) (ocr.Result, error) {
	return s.result, s.err
}

func testSettings() config.Settings {
	return config.Settings{
		MaxInputBytes:          1024,
		MultipartOverheadBytes: 4096,
		InferenceTimeout:       50 * time.Millisecond,
		RequestsPerMinute:      60,
		RateBurst:              100,
		RateMaxEntries:         100,
		RateEntryTTL:           time.Hour,
		MaxConcurrent:          8,
	}
}

func newTestRouter(t *testing.T, detector *stubDetector, ready ReadinessChecker, settings config.Settings, logBuf *bytes.Buffer) http.Handler {
	t.Helper()
	if detector == nil {
		detector = &stubDetector{
			response: domain.Response{
				InputHash:        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
				DetectedEntities: []domain.DetectedEntity{},
			},
		}
	}
	if ready == nil {
		ready = stubReady{}
	}
	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	if logBuf != nil {
		logger = slog.New(slog.NewTextHandler(logBuf, &slog.HandlerOptions{Level: slog.LevelInfo}))
	}
	resolver := limits.NewResolver(nil)
	limiter := limits.NewSourceLimiter(settings.RequestsPerMinute, settings.RateBurst, settings.RateMaxEntries, settings.RateEntryTTL, nil)
	return NewRouter(Dependencies{
		Settings:  settings,
		Detector:  detector,
		Readiness: ready,
		Limit:     limits.NewMiddleware(resolver, limiter, settings.MaxConcurrent),
		Logger:    logger,
	})
}

func multipartRequest(t *testing.T, parts func(*multipart.Writer), remoteAddr string) *http.Request {
	t.Helper()
	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	parts(w)
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/v1/find/ascii", bytes.NewReader(body.Bytes()))
	req.Header.Set("Content-Type", w.FormDataContentType())
	if remoteAddr == "" {
		remoteAddr = "203.0.113.10:1234"
	}
	req.RemoteAddr = remoteAddr
	return req
}

func writeInput(t *testing.T, w *multipart.Writer, value string, contentType string) {
	t.Helper()
	headers := map[string][]string{
		"Content-Disposition": {`form-data; name="input"`},
	}
	if contentType != "" {
		headers["Content-Type"] = []string{contentType}
	}
	part, err := w.CreatePart(headers)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.WriteString(part, value); err != nil {
		t.Fatal(err)
	}
}

func assertProblem(t *testing.T, rec *httptest.ResponseRecorder, status int) Problem {
	t.Helper()
	if rec.Code != status {
		t.Fatalf("status %d, want %d body=%s", rec.Code, status, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/problem+json" {
		t.Fatalf("content-type %q", ct)
	}
	if rec.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("cache-control %q", rec.Header().Get("Cache-Control"))
	}
	if rec.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("nosniff missing")
	}
	var problem Problem
	if err := json.Unmarshal(rec.Body.Bytes(), &problem); err != nil {
		t.Fatal(err)
	}
	if problem.Status != status {
		t.Fatalf("problem status %d", problem.Status)
	}
	if !strings.HasPrefix(problem.Type, "https://piisser.dev/problems/") {
		t.Fatalf("problem type %q", problem.Type)
	}
	if problem.Title == "" || problem.Detail == "" {
		t.Fatalf("missing title/detail: %+v", problem)
	}
	assertNoMarker(t, rec, "")
	return problem
}

func assertNoMarker(t *testing.T, rec *httptest.ResponseRecorder, logs string) {
	t.Helper()
	if strings.Contains(rec.Body.String(), privateMarker) {
		t.Fatalf("response body leaked marker")
	}
	for key, values := range rec.Header() {
		for _, value := range values {
			if strings.Contains(value, privateMarker) {
				t.Fatalf("header %s leaked marker", key)
			}
		}
	}
	if strings.Contains(logs, privateMarker) {
		t.Fatalf("logs leaked marker: %s", logs)
	}
	var problem Problem
	if err := json.Unmarshal(rec.Body.Bytes(), &problem); err == nil {
		if strings.Contains(problem.Detail, privateMarker) || strings.Contains(problem.Title, privateMarker) || strings.Contains(problem.Type, privateMarker) {
			t.Fatalf("problem leaked marker: %+v", problem)
		}
	}
}

func TestFindASCIISuccessFields(t *testing.T) {
	var logBuf bytes.Buffer
	detector := &stubDetector{
		response: domain.Response{
			InputHash:      "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
			BytesProcessed: 5,
			DetectedEntities: []domain.DetectedEntity{{
				Type:       domain.EntityTypePII,
				SubType:    domain.SubTypeEmail,
				Start:      0,
				End:        5,
				EntityHash: "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
			}},
		},
	}
	router := newTestRouter(t, detector, nil, testSettings(), &logBuf)
	req := multipartRequest(t, func(w *multipart.Writer) {
		writeInput(t, w, "hello", "text/plain")
	}, "")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d body=%s", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
		t.Fatalf("content-type %q", ct)
	}
	if rec.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("cache-control %q", rec.Header().Get("Cache-Control"))
	}
	if rec.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("nosniff missing")
	}
	var resp domain.Response
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.InputHash != detector.response.InputHash {
		t.Fatalf("input_hash %q", resp.InputHash)
	}
	if resp.BytesProcessed != 5 {
		t.Fatalf("bytes_processed %d", resp.BytesProcessed)
	}
	if resp.ElapsedTimeMs < 0 {
		t.Fatalf("elapsed_time_ms %d", resp.ElapsedTimeMs)
	}
	if len(resp.DetectedEntities) != 1 {
		t.Fatalf("entities %#v", resp.DetectedEntities)
	}
	ent := resp.DetectedEntities[0]
	if ent.Type != domain.EntityTypePII || ent.SubType != domain.SubTypeEmail || ent.Start != 0 || ent.End != 5 || ent.EntityHash == "" {
		t.Fatalf("entity %#v", ent)
	}
	assertNoMarker(t, rec, logBuf.String())
	logs := logBuf.String()
	for _, forbidden := range []string{"hello", "query", "X-Forwarded", "203.0.113", "bbbbbbbb"} {
		if strings.Contains(logs, forbidden) {
			t.Fatalf("unsafe log content %q in %s", forbidden, logs)
		}
	}
	for _, required := range []string{"request_id=", "method=POST", "route=", "status=200", "bytes=", "duration"} {
		if !strings.Contains(logs, required) {
			t.Fatalf("missing log field %q in %s", required, logs)
		}
	}
}

func TestFindImageReturnsBoxesWithoutPlaintext(t *testing.T) {
	settings := testSettings()
	settings.MaxImageBytes = 1024
	settings.OCRTimeout = time.Second
	detector := &stubDetector{
		response: domain.Response{
			InputHash: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
			DetectedEntities: []domain.DetectedEntity{{
				Type:       domain.EntityTypePII,
				SubType:    domain.SubTypePerson,
				Start:      0,
				End:        12,
				EntityHash: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
			}},
		},
	}
	router := newTestImageRouter(t, detector, stubOCR{
		result: ocr.Result{
			Text: []byte("Ada Lovelace"),
			Tokens: []ocr.Token{
				{Text: "Ada", Start: 0, End: 3, Box: domain.Box{X: 1, Y: 2, Width: 3, Height: 4}},
				{Text: "Lovelace", Start: 4, End: 12, Box: domain.Box{X: 5, Y: 2, Width: 7, Height: 4}},
			},
		},
	}, settings)
	req := imageMultipartRequest(t, minimalPNG())
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status %d body=%s", rec.Code, rec.Body.String())
	}
	var response domain.ImageResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
		t.Fatal(err)
	}
	if response.OCRHash != detector.response.InputHash {
		t.Fatalf("ocr_hash %q", response.OCRHash)
	}
	if len(response.DetectedEntities) != 1 || response.DetectedEntities[0].Box != (domain.Box{X: 1, Y: 2, Width: 11, Height: 4}) {
		t.Fatalf("entities %#v", response.DetectedEntities)
	}
	if strings.Contains(rec.Body.String(), "Ada") || strings.Contains(rec.Body.String(), "Lovelace") {
		t.Fatalf("response leaked OCR text: %s", rec.Body.String())
	}
}

func TestFindImageUnavailableOCR(t *testing.T) {
	settings := testSettings()
	settings.MaxImageBytes = 1024
	settings.OCRTimeout = time.Second
	router := newTestImageRouter(t, nil, stubOCR{err: ocr.ErrUnavailable}, settings)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, imageMultipartRequest(t, minimalPNG()))
	assertProblem(t, rec, http.StatusServiceUnavailable)
}

func TestFindImageOCRResultStatusCoverage(t *testing.T) {
	newSettings := func() config.Settings {
		settings := testSettings()
		settings.MaxImageBytes = 1024
		settings.OCRTimeout = time.Second
		return settings
	}

	t.Run("413_text_too_large", func(t *testing.T) {
		settings := newSettings()
		settings.MaxInputBytes = 3
		router := newTestImageRouter(t, nil, stubOCR{result: ocr.Result{Text: []byte("four")}}, settings)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, imageMultipartRequest(t, minimalPNG()))
		assertProblem(t, rec, http.StatusRequestEntityTooLarge)
	})

	t.Run("422_non_ascii_text", func(t *testing.T) {
		router := newTestImageRouter(t, nil, stubOCR{result: ocr.Result{Text: []byte("Café")}}, newSettings())
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, imageMultipartRequest(t, minimalPNG()))
		assertProblem(t, rec, http.StatusUnprocessableEntity)
	})

	t.Run("504_deadline", func(t *testing.T) {
		router := newTestImageRouter(t, nil, stubOCR{err: context.DeadlineExceeded}, newSettings())
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, imageMultipartRequest(t, minimalPNG()))
		assertProblem(t, rec, http.StatusGatewayTimeout)
	})

	t.Run("200_empty_text", func(t *testing.T) {
		detector := &stubDetector{
			response: domain.Response{
				InputHash:        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
				DetectedEntities: []domain.DetectedEntity{},
			},
		}
		router := newTestImageRouter(t, detector, stubOCR{result: ocr.Result{}}, newSettings())
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, imageMultipartRequest(t, minimalPNG()))
		if rec.Code != http.StatusOK {
			t.Fatalf("status %d body=%s", rec.Code, rec.Body.String())
		}
		var response domain.ImageResponse
		if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
			t.Fatal(err)
		}
		if response.OCRHash != detector.response.InputHash {
			t.Fatalf("ocr_hash %q", response.OCRHash)
		}
		if len(response.DetectedEntities) != 0 {
			t.Fatalf("entities %#v", response.DetectedEntities)
		}
	})
}

func newTestImageRouter(t *testing.T, detector *stubDetector, runner ocr.Runner, settings config.Settings) http.Handler {
	t.Helper()
	if detector == nil {
		detector = &stubDetector{response: domain.Response{DetectedEntities: []domain.DetectedEntity{}}}
	}
	return NewRouter(Dependencies{
		Settings:  settings,
		Detector:  detector,
		Readiness: stubReady{},
		OCR:       runner,
		Limit:     func(next http.Handler) http.Handler { return next },
		Logger:    slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
}

func imageMultipartRequest(t *testing.T, image []byte) *http.Request {
	t.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreatePart(textproto.MIMEHeader{
		"Content-Disposition": {`form-data; name="input"; filename="image.png"`},
		"Content-Type":        {"image/png"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := part.Write(image); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/v1/find/image", &body)
	req.Header.Set("Content-Type", writer.FormDataContentType())
	req.RemoteAddr = "203.0.113.10:1234"
	return req
}

func minimalPNG() []byte {
	return []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}
}

func TestFindASCIIClearsInputAndTimesInference(t *testing.T) {
	detector := &stubDetector{
		response: domain.Response{
			InputHash:        "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
			DetectedEntities: []domain.DetectedEntity{},
		},
		retain: true,
	}
	settings := testSettings()
	settings.InferenceTimeout = 20 * time.Millisecond
	router := newTestRouter(t, detector, nil, settings, nil)
	req := multipartRequest(t, func(w *multipart.Writer) {
		writeInput(t, w, "abcdef", "")
	}, "")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d", rec.Code)
	}
	detector.mu.Lock()
	defer detector.mu.Unlock()
	if detector.calls != 1 {
		t.Fatalf("calls %d", detector.calls)
	}
	deadline, ok := detector.lastCtx.Deadline()
	if !ok {
		t.Fatal("expected inference deadline")
	}
	if time.Until(deadline) > settings.InferenceTimeout {
		t.Fatalf("deadline too far: %v", time.Until(deadline))
	}
	if len(detector.retained) != 6 {
		t.Fatalf("retained len %d", len(detector.retained))
	}
	for i, b := range detector.retained {
		if b != 0 {
			t.Fatalf("input byte %d not cleared: %d", i, b)
		}
	}
}

func TestFindASCIIStatusCoverage(t *testing.T) {
	settings := testSettings()

	t.Run("400_missing", func(t *testing.T) {
		var logBuf bytes.Buffer
		router := newTestRouter(t, nil, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			part, err := w.CreateFormField("other")
			if err != nil {
				t.Fatal(err)
			}
			_, _ = io.WriteString(part, privateMarker)
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusBadRequest)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("400_extra", func(t *testing.T) {
		var logBuf bytes.Buffer
		router := newTestRouter(t, nil, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, "ok", "")
			part, err := w.CreateFormField("input")
			if err != nil {
				t.Fatal(err)
			}
			_, _ = io.WriteString(part, privateMarker)
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusBadRequest)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("400_empty", func(t *testing.T) {
		var logBuf bytes.Buffer
		router := newTestRouter(t, nil, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, "", "")
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusBadRequest)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("400_malformed", func(t *testing.T) {
		var logBuf bytes.Buffer
		router := newTestRouter(t, nil, nil, settings, &logBuf)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/find/ascii", strings.NewReader("--bad\r\n"+privateMarker))
		req.Header.Set("Content-Type", "multipart/form-data; boundary=bad")
		req.RemoteAddr = "203.0.113.10:1"
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusBadRequest)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("413_input", func(t *testing.T) {
		var logBuf bytes.Buffer
		router := newTestRouter(t, nil, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, strings.Repeat("a", int(settings.MaxInputBytes)+1), "")
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusRequestEntityTooLarge)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("413_complete_body", func(t *testing.T) {
		var logBuf bytes.Buffer
		tight := settings
		tight.MaxInputBytes = 16
		tight.MultipartOverheadBytes = 0
		router := newTestRouter(t, nil, nil, tight, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, "abcdefghijklmnop", "")
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusRequestEntityTooLarge)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("415_request", func(t *testing.T) {
		var logBuf bytes.Buffer
		router := newTestRouter(t, nil, nil, settings, &logBuf)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/find/ascii", strings.NewReader(`{"input":"`+privateMarker+`"}`))
		req.Header.Set("Content-Type", "application/json")
		req.RemoteAddr = "203.0.113.10:1"
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusUnsupportedMediaType)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("415_part", func(t *testing.T) {
		var logBuf bytes.Buffer
		router := newTestRouter(t, nil, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, privateMarker, "application/json")
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusUnsupportedMediaType)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("422_ascii", func(t *testing.T) {
		var logBuf bytes.Buffer
		router := newTestRouter(t, nil, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, "ok\x00"+privateMarker, "")
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusUnprocessableEntity)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("429_rate", func(t *testing.T) {
		var logBuf bytes.Buffer
		limited := settings
		limited.RequestsPerMinute = 60
		limited.RateBurst = 1
		router := newTestRouter(t, nil, nil, limited, &logBuf)
		req1 := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, "one", "")
		}, "198.51.100.9:1")
		rec1 := httptest.NewRecorder()
		router.ServeHTTP(rec1, req1)
		if rec1.Code != http.StatusOK {
			t.Fatalf("first status %d", rec1.Code)
		}
		req2 := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, privateMarker, "")
		}, "198.51.100.9:2")
		rec2 := httptest.NewRecorder()
		router.ServeHTTP(rec2, req2)
		assertProblem(t, rec2, http.StatusTooManyRequests)
		assertNoMarker(t, rec2, logBuf.String())
	})

	t.Run("429_concurrency", func(t *testing.T) {
		entered := make(chan struct{})
		detector := &stubDetector{
			delay:   200 * time.Millisecond,
			entered: entered,
			response: domain.Response{
				InputHash:        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
				DetectedEntities: []domain.DetectedEntity{},
			},
		}
		limited := settings
		limited.MaxConcurrent = 1
		limited.RateBurst = 100
		limited.InferenceTimeout = time.Second
		router := newTestRouter(t, detector, nil, limited, nil)

		done := make(chan struct{})
		go func() {
			defer close(done)
			req := multipartRequest(t, func(w *multipart.Writer) {
				writeInput(t, w, "hold", "")
			}, "203.0.113.1:1")
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
		}()
		<-entered
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, privateMarker, "")
		}, "203.0.113.2:2")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusTooManyRequests)
		assertNoMarker(t, rec, "")
		<-done
	})

	t.Run("502_invalid_model", func(t *testing.T) {
		var logBuf bytes.Buffer
		detector := &stubDetector{err: inference.ErrInvalidResponse}
		router := newTestRouter(t, detector, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, privateMarker, "")
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusBadGateway)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("503_unavailable", func(t *testing.T) {
		var logBuf bytes.Buffer
		detector := &stubDetector{err: inference.ErrUnavailable}
		router := newTestRouter(t, detector, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, privateMarker, "")
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusServiceUnavailable)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("504_deadline", func(t *testing.T) {
		var logBuf bytes.Buffer
		detector := &stubDetector{err: context.DeadlineExceeded}
		router := newTestRouter(t, detector, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, privateMarker, "")
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		assertProblem(t, rec, http.StatusGatewayTimeout)
		assertNoMarker(t, rec, logBuf.String())
	})

	t.Run("500_unknown_no_leak", func(t *testing.T) {
		var logBuf bytes.Buffer
		detector := &stubDetector{err: errors.New("secret boom " + privateMarker)}
		router := newTestRouter(t, detector, nil, settings, &logBuf)
		req := multipartRequest(t, func(w *multipart.Writer) {
			writeInput(t, w, "safe", "")
		}, "")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		problem := assertProblem(t, rec, http.StatusInternalServerError)
		if strings.Contains(problem.Detail, "secret") || strings.Contains(problem.Detail, privateMarker) {
			t.Fatalf("leaked error detail: %q", problem.Detail)
		}
		assertNoMarker(t, rec, logBuf.String())
	})
}

func TestHealthLiveReady(t *testing.T) {
	t.Run("live_200", func(t *testing.T) {
		router := newTestRouter(t, nil, stubReady{err: errors.New("ignored")}, testSettings(), nil)
		req := httptest.NewRequest(http.MethodGet, "/health/live", nil)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status %d", rec.Code)
		}
	})

	t.Run("ready_200", func(t *testing.T) {
		router := newTestRouter(t, nil, stubReady{}, testSettings(), nil)
		req := httptest.NewRequest(http.MethodGet, "/health/ready", nil)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status %d", rec.Code)
		}
	})

	t.Run("ready_503", func(t *testing.T) {
		var logBuf bytes.Buffer
		router := newTestRouter(t, nil, stubReady{err: errors.New(privateMarker)}, testSettings(), &logBuf)
		req := httptest.NewRequest(http.MethodGet, "/health/ready", nil)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("status %d body=%s", rec.Code, rec.Body.String())
		}
		assertNoMarker(t, rec, logBuf.String())
	})
}

func TestDocsAndOpenAPIRoutes(t *testing.T) {
	router := newTestRouter(t, nil, nil, testSettings(), nil)

	recRedirect := httptest.NewRecorder()
	router.ServeHTTP(recRedirect, httptest.NewRequest(http.MethodGet, "/api/v1/docs", nil))
	if recRedirect.Code != http.StatusMovedPermanently && recRedirect.Code != http.StatusFound && recRedirect.Code != http.StatusTemporaryRedirect && recRedirect.Code != http.StatusPermanentRedirect {
		t.Fatalf("docs redirect status %d", recRedirect.Code)
	}
	if loc := recRedirect.Header().Get("Location"); loc != "/api/v1/docs/" {
		t.Fatalf("location %q", loc)
	}

	recDocs := httptest.NewRecorder()
	router.ServeHTTP(recDocs, httptest.NewRequest(http.MethodGet, "/api/v1/docs/", nil))
	if recDocs.Code != http.StatusOK {
		t.Fatalf("docs status %d", recDocs.Code)
	}

	recOpenAPI := httptest.NewRecorder()
	router.ServeHTTP(recOpenAPI, httptest.NewRequest(http.MethodGet, "/api/v1/openapi.json", nil))
	if recOpenAPI.Code != http.StatusOK {
		t.Fatalf("openapi status %d", recOpenAPI.Code)
	}
	if !json.Valid(recOpenAPI.Body.Bytes()) {
		t.Fatal("openapi body is not JSON")
	}
}
