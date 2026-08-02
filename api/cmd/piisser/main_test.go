package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRunFailsWhenCoreDumpsCannotBeDisabled(t *testing.T) {
	err := run(
		context.Background(),
		env(map[string]string{}),
		io.Discard,
		io.Discard,
		func() error { return errors.New("limit denied") },
	)
	if err == nil || !strings.Contains(err.Error(), "limit denied") {
		t.Fatalf("got %v", err)
	}
}

func TestRunFailsOnInvalidSettings(t *testing.T) {
	err := run(
		context.Background(),
		env(map[string]string{}),
		io.Discard,
		io.Discard,
		func() error { return nil },
	)
	if err == nil || !strings.Contains(err.Error(), "HMAC") {
		t.Fatalf("got %v", err)
	}
}

func TestRunFailsOnInvalidPatternOverride(t *testing.T) {
	keyFile := writeKeyFile(t)
	patterns := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(patterns, []byte(`[{"name":"x","type":"pii","sub_type":"email","pattern":"[","priority":1,"validator":"none"}]`), 0o600); err != nil {
		t.Fatal(err)
	}
	err := run(
		context.Background(),
		env(map[string]string{
			"PIISSER_HMAC_KEY_FILE": keyFile,
			"PIISSER_PATTERNS_FILE": patterns,
		}),
		io.Discard,
		io.Discard,
		func() error { return nil },
	)
	if err == nil {
		t.Fatal("expected pattern load error")
	}
}

func TestRunFailsWhenSidecarNotReady(t *testing.T) {
	keyFile := writeKeyFile(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "down", http.StatusServiceUnavailable)
	}))
	t.Cleanup(server.Close)

	err := run(
		context.Background(),
		env(map[string]string{
			"PIISSER_HMAC_KEY_FILE":           keyFile,
			"PIISSER_INFERENCE_URL":           "http://127.0.0.1" + portSuffix(t, server.URL),
			"PIISSER_LISTEN_ADDRESS":          "127.0.0.1:0",
			"PIISSER_INFERENCE_READY_TIMEOUT": "400ms",
		}),
		io.Discard,
		io.Discard,
		func() error { return nil },
	)
	if err == nil || !strings.Contains(strings.ToLower(err.Error()), "readiness") {
		t.Fatalf("got %v", err)
	}
}

func TestRunReturnsWhenContextAlreadyCanceled(t *testing.T) {
	keyFile := writeKeyFile(t)
	server := readyServer(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := run(
		ctx,
		env(map[string]string{
			"PIISSER_HMAC_KEY_FILE":  keyFile,
			"PIISSER_INFERENCE_URL":  "http://127.0.0.1" + portSuffix(t, server.URL),
			"PIISSER_LISTEN_ADDRESS": "127.0.0.1:0",
		}),
		io.Discard,
		io.Discard,
		func() error { return nil },
	)
	if err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
}

func TestRunGracefulShutdown(t *testing.T) {
	keyFile := writeKeyFile(t)
	sidecar := readyServer(t)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	if err := ln.Close(); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		done <- run(
			ctx,
			env(map[string]string{
				"PIISSER_HMAC_KEY_FILE":  keyFile,
				"PIISSER_INFERENCE_URL":  "http://127.0.0.1" + portSuffix(t, sidecar.URL),
				"PIISSER_LISTEN_ADDRESS": addr,
			}),
			io.Discard,
			io.Discard,
			func() error { return nil },
		)
	}()

	deadline := time.Now().Add(3 * time.Second)
	for {
		resp, err := http.Get("http://" + addr + "/health/live")
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				break
			}
		}
		if time.Now().After(deadline) {
			cancel()
			t.Fatalf("server did not become live: %v", err)
		}
		time.Sleep(20 * time.Millisecond)
	}

	cancel()
	select {
	case err := <-done:
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("run error: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("run did not return after cancel")
	}

	_, err = http.Get("http://" + addr + "/health/live")
	if err == nil {
		t.Fatal("expected listener to be closed")
	}
}

func writeKeyFile(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "hmac.key")
	encoded := base64.StdEncoding.EncodeToString(bytes.Repeat([]byte{7}, 32))
	if err := os.WriteFile(path, []byte(encoded+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func env(values map[string]string) func(string) string {
	return func(key string) string {
		return values[key]
	}
}

func readyServer(t *testing.T) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health/ready" {
			http.NotFound(w, r)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(server.Close)
	return server
}

func portSuffix(t *testing.T, rawURL string) string {
	t.Helper()
	u := strings.TrimPrefix(rawURL, "http://127.0.0.1")
	u = strings.TrimPrefix(u, "http://localhost")
	if !strings.HasPrefix(u, ":") {
		t.Fatalf("unexpected server url %q", rawURL)
	}
	return u
}
