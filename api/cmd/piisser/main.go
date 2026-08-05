package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/danielmatthewsgrout/piisser/api/internal/config"
	"github.com/danielmatthewsgrout/piisser/api/internal/detection"
	"github.com/danielmatthewsgrout/piisser/api/internal/httpapi"
	"github.com/danielmatthewsgrout/piisser/api/internal/inference"
	"github.com/danielmatthewsgrout/piisser/api/internal/limits"
	"github.com/danielmatthewsgrout/piisser/api/internal/ocr"
	"github.com/danielmatthewsgrout/piisser/api/internal/patterns"
	"github.com/danielmatthewsgrout/piisser/api/internal/profanity"
	"github.com/danielmatthewsgrout/piisser/api/internal/security"
	"golang.org/x/sys/unix"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, os.Getenv, os.Stdout, os.Stderr, disableCoreDumps); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func disableCoreDumps() error {
	return unix.Setrlimit(unix.RLIMIT_CORE, &unix.Rlimit{})
}

func run(
	ctx context.Context,
	getenv func(string) string,
	stdout, _ io.Writer,
	disableCoreDumpsFn func() error,
) error {
	if err := disableCoreDumpsFn(); err != nil {
		return fmt.Errorf("disable core dumps: %w", err)
	}

	settings, err := config.Load(getenv)
	if err != nil {
		return err
	}
	defer security.Clear(settings.HMACKey)

	regexDetector, err := loadPatterns(settings.PatternsFile)
	if err != nil {
		return err
	}

	profanityDetector, err := loadProfanity(settings.ProfanityList, settings.ProfanityMinConfidence)
	if err != nil {
		return err
	}

	digester, err := security.NewDigester(settings.HMACKey)
	if err != nil {
		return err
	}
	defer digester.Close()

	if err := ctx.Err(); err != nil {
		return err
	}

	client := inference.NewClient(settings.InferenceURL, &http.Client{}, 1<<20)
	if err := waitForInference(ctx, client, settings.InferenceReadyTimeout); err != nil {
		return fmt.Errorf("inference readiness: %w", err)
	}

	service := detection.NewService(regexDetector, client, profanityDetector, digester)
	resolver := limits.NewResolver(settings.TrustedProxies)
	limiter := limits.NewSourceLimiter(
		settings.RequestsPerMinute,
		settings.RateBurst,
		settings.RateMaxEntries,
		settings.RateEntryTTL,
		nil,
	)
	logger := slog.New(slog.NewTextHandler(stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	ocrRunner := ocr.Tesseract{
		Bin:         settings.TesseractBin,
		TessdataDir: settings.TessdataDir,
	}
	router := httpapi.NewRouter(httpapi.Dependencies{
		Settings:  settings,
		Detector:  service,
		Readiness: client,
		OCR:       ocrRunner,
		Limit:     limits.NewMiddleware(resolver, limiter, settings.MaxConcurrent),
		Logger:    logger,
	})

	server := &http.Server{
		Addr:              settings.ListenAddress,
		Handler:           router,
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    64 << 10,
		BaseContext:       func(net.Listener) context.Context { return ctx },
	}

	errCh := make(chan error, 1)
	go func() {
		err := server.ListenAndServe()
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
			return
		}
		errCh <- nil
	}()

	select {
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = server.Shutdown(shutdownCtx)
		if err := <-errCh; err != nil {
			return err
		}
		return ctx.Err()
	case err := <-errCh:
		return err
	}
}

func waitForInference(ctx context.Context, client *inference.Client, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	var last error
	for {
		if err := ctx.Err(); err != nil {
			if last != nil {
				return last
			}
			return err
		}
		probeBudget := time.Second
		remaining := time.Until(deadline)
		if remaining <= 0 {
			if last != nil {
				return last
			}
			return context.DeadlineExceeded
		}
		if remaining < probeBudget {
			probeBudget = remaining
		}
		probeCtx, cancel := context.WithTimeout(ctx, probeBudget)
		last = client.Ready(probeCtx)
		cancel()
		if last == nil {
			return nil
		}
		select {
		case <-ctx.Done():
			return last
		case <-time.After(200 * time.Millisecond):
		}
	}
}

func loadPatterns(path string) (*patterns.Detector, error) {
	if path == "" {
		return patterns.LoadDefault()
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return patterns.Load(data)
}

func loadProfanity(path string, minConfidence float64) (*profanity.Detector, error) {
	var (
		entries []profanity.Entry
		err     error
	)
	if path == "" {
		entries, err = profanity.DefaultList()
	} else {
		entries, err = profanity.LoadListFile(path)
	}
	if err != nil {
		return nil, fmt.Errorf("profanity list: %w", err)
	}
	return profanity.NewDetector(entries, minConfidence), nil
}
