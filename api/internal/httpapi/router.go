package httpapi

import (
	_ "embed"
	"log/slog"
	"net/http"

	"github.com/danielmatthewsgrout/piisser/api/internal/config"
	"github.com/danielmatthewsgrout/piisser/api/internal/ocr"
	swaggerui "github.com/swaggest/swgui/v5emb"
)

//go:embed openapi.json
var openAPIJSON []byte

type Dependencies struct {
	Settings  config.Settings
	Detector  Detector
	Readiness ReadinessChecker
	OCR       ocr.Runner
	Limit     func(http.Handler) http.Handler
	Logger    *slog.Logger
}

func NewRouter(deps Dependencies) http.Handler {
	h := &handler{
		settings:  deps.Settings,
		detector:  deps.Detector,
		readiness: deps.Readiness,
		ocr:       deps.OCR,
	}

	mux := http.NewServeMux()

	var find http.Handler = http.HandlerFunc(h.findASCII)
	if deps.Limit != nil {
		find = deps.Limit(find)
	}
	mux.Handle("POST /api/v1/find/ascii", find)
	var findImage http.Handler = http.HandlerFunc(h.findImage)
	if deps.Limit != nil {
		findImage = deps.Limit(findImage)
	}
	mux.Handle("POST /api/v1/find/image", findImage)
	mux.HandleFunc("GET /api/v1/openapi.json", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(openAPIJSON)
	})
	mux.HandleFunc("GET /api/v1/docs", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/api/v1/docs/", http.StatusMovedPermanently)
	})
	mux.Handle("GET /api/v1/docs/", swaggerui.New(
		"PiiSSER API",
		"/api/v1/openapi.json",
		"/api/v1/docs/",
	))
	mux.HandleFunc("GET /health/live", h.live)
	mux.HandleFunc("GET /health/ready", h.ready)

	return withLogging(deps.Logger, mux)
}
