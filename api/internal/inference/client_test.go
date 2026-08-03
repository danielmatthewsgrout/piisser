package inference

import (
	"bytes"
	"context"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

func clientFor(t *testing.T, rawURL string, maxResponseBytes int64) *Client {
	t.Helper()
	parsed, err := url.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}
	return NewClient(parsed, http.DefaultClient, maxResponseBytes)
}

func TestDetectSendsRawBytesAndReturnsCandidates(t *testing.T) {
	input := []byte("Meet Ada Lovelace")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Fatalf("method %s", r.Method)
		}
		if r.URL.Path != "/infer" {
			t.Fatalf("path %s", r.URL.Path)
		}
		if got := r.Header.Get("Content-Type"); got != "application/octet-stream" {
			t.Fatalf("content-type %q", got)
		}
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(body, input) {
			t.Fatalf("received %q", body)
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"entities":[{"sub_type":"person","start":5,"end":17,"confidence":0.99}]}`)
	}))
	defer server.Close()

	candidates, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), input)
	if err != nil {
		t.Fatal(err)
	}
	if len(candidates) != 1 {
		t.Fatalf("unexpected candidates: %#v", candidates)
	}
	got := candidates[0]
	if got.Type != domain.EntityTypePII ||
		got.SubType != domain.SubTypePerson ||
		got.Start != 5 ||
		got.End != 17 ||
		got.Source != domain.SourceModel ||
		got.Priority != 0 ||
		got.Confidence != 0.99 {
		t.Fatalf("unexpected candidate: %#v", got)
	}
}

func TestDetectMapsAddressSubtype(t *testing.T) {
	input := []byte("123 Main Street")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"entities":[{"sub_type":"address","start":0,"end":15,"confidence":1}]}`)
	}))
	defer server.Close()

	candidates, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), input)
	if err != nil {
		t.Fatal(err)
	}
	if len(candidates) != 1 || candidates[0].SubType != domain.SubTypeAddress {
		t.Fatalf("unexpected candidates: %#v", candidates)
	}
}

func TestDetectRejectsNon200(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		io.WriteString(w, `{"secret":"do-not-leak"}`)
	}))
	defer server.Close()

	_, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), []byte("hi"))
	if !errors.Is(err, ErrUnavailable) {
		t.Fatalf("got %v", err)
	}
	if strings.Contains(err.Error(), "do-not-leak") {
		t.Fatalf("error leaked body: %v", err)
	}
}

func TestDetectRejectsOversizedResponse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"entities":[]}`+strings.Repeat(" ", 64))
	}))
	defer server.Close()

	_, err := clientFor(t, server.URL, 8).Detect(context.Background(), []byte("hi"))
	if !errors.Is(err, ErrInvalidResponse) {
		t.Fatalf("got %v", err)
	}
}

func TestDetectRejectsTrailingJSON(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"entities":[]}{"entities":[]}`)
	}))
	defer server.Close()

	_, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), []byte("hi"))
	if !errors.Is(err, ErrInvalidResponse) {
		t.Fatalf("got %v", err)
	}
}

func TestDetectRejectsUnknownFields(t *testing.T) {
	cases := []string{
		`{"entities":[],"extra":true}`,
		`{"entities":[{"sub_type":"person","start":0,"end":1,"confidence":1,"extra":true}]}`,
	}
	for _, body := range cases {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, body)
		}))
		_, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), []byte("x"))
		server.Close()
		if !errors.Is(err, ErrInvalidResponse) {
			t.Fatalf("body %s: got %v", body, err)
		}
	}
}

func TestDetectMapsAllModelSubtypes(t *testing.T) {
	subtypes := []domain.SubType{
		domain.SubTypePerson,
		domain.SubTypeAddress,
		domain.SubTypeEmail,
		domain.SubTypePhone,
		domain.SubTypeIPAddress,
		domain.SubTypePaymentCard,
		domain.SubTypeSSN,
		domain.SubTypeDateOfBirth,
		domain.SubTypePassport,
		domain.SubTypeDriversLicense,
		domain.SubTypeIBAN,
		domain.SubTypeUsername,
		domain.SubTypeURL,
	}
	for _, subType := range subtypes {
		t.Run(string(subType), func(t *testing.T) {
			input := []byte("abcdefghij")
			payload := `{"entities":[{"sub_type":"` + string(subType) + `","start":0,"end":4,"confidence":0.9}]}`
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				io.WriteString(w, payload)
			}))
			defer server.Close()
			candidates, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), input)
			if err != nil {
				t.Fatal(err)
			}
			if len(candidates) != 1 || candidates[0].SubType != subType || candidates[0].Type != domain.EntityTypePII {
				t.Fatalf("unexpected %#v", candidates)
			}
		})
	}
}

func TestDetectRejectsUnsupportedSubtype(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"entities":[{"sub_type":"nope","start":0,"end":1,"confidence":1}]}`)
	}))
	defer server.Close()

	_, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), []byte("x"))
	if !errors.Is(err, ErrInvalidResponse) {
		t.Fatalf("got %v", err)
	}
}

func TestDetectRejectsAPISecretFromModel(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"entities":[{"sub_type":"api_secret","start":0,"end":1,"confidence":1}]}`)
	}))
	defer server.Close()

	_, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), []byte("x"))
	if !errors.Is(err, ErrInvalidResponse) {
		t.Fatalf("got %v", err)
	}
}

func TestDetectRejectsInvalidSpans(t *testing.T) {
	input := []byte("abcdef")
	cases := []string{
		`{"entities":[{"sub_type":"person","start":-1,"end":2,"confidence":1}]}`,
		`{"entities":[{"sub_type":"person","start":3,"end":2,"confidence":1}]}`,
		`{"entities":[{"sub_type":"person","start":0,"end":7,"confidence":1}]}`,
		`{"entities":[{"sub_type":"person","start":7,"end":8,"confidence":1}]}`,
	}
	for _, body := range cases {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, body)
		}))
		_, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), input)
		server.Close()
		if !errors.Is(err, ErrInvalidResponse) {
			t.Fatalf("body %s: got %v", body, err)
		}
	}
}

func TestDetectRejectsInvalidConfidence(t *testing.T) {
	cases := []string{
		`{"entities":[{"sub_type":"person","start":0,"end":1,"confidence":-0.1}]}`,
		`{"entities":[{"sub_type":"person","start":0,"end":1,"confidence":1.1}]}`,
	}
	for _, body := range cases {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, body)
		}))
		_, err := clientFor(t, server.URL, 1<<20).Detect(context.Background(), []byte("x"))
		server.Close()
		if !errors.Is(err, ErrInvalidResponse) {
			t.Fatalf("body %s: got %v", body, err)
		}
	}
}

func TestValidateConfidenceRejectsNaNAndInf(t *testing.T) {
	for _, value := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if err := validateConfidence(value); !errors.Is(err, ErrInvalidResponse) {
			t.Fatalf("value %v: got %v", value, err)
		}
	}
	if err := validateConfidence(0); err != nil {
		t.Fatal(err)
	}
	if err := validateConfidence(1); err != nil {
		t.Fatal(err)
	}
}

func TestDetectHonorsContextCancellation(t *testing.T) {
	started := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(started)
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}))
	defer server.Close()

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := clientFor(t, server.URL, 1<<20).Detect(ctx, []byte("hi"))
		errCh <- err
	}()
	<-started
	cancel()
	err := <-errCh
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
}

func TestReadyAcceptsOnly200(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			t.Fatalf("method %s", r.Method)
		}
		if r.URL.Path != "/health/ready" {
			t.Fatalf("path %s", r.URL.Path)
		}
		w.WriteHeader(http.StatusOK)
		io.WriteString(w, strings.Repeat("x", 100))
	}))
	defer server.Close()

	if err := clientFor(t, server.URL, 1<<20).Ready(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestReadyRejectsNon200(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, `not-ready-secret`)
	}))
	defer server.Close()

	err := clientFor(t, server.URL, 1<<20).Ready(context.Background())
	if !errors.Is(err, ErrUnavailable) {
		t.Fatalf("got %v", err)
	}
	if strings.Contains(err.Error(), "not-ready-secret") {
		t.Fatalf("error leaked body: %v", err)
	}
}

func TestReadyHonorsContextCancellation(t *testing.T) {
	started := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(started)
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}))
	defer server.Close()

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		errCh <- clientFor(t, server.URL, 1<<20).Ready(ctx)
	}()
	<-started
	cancel()
	err := <-errCh
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
}

func TestReadyDiscardsAtMost4KiB(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		io.WriteString(w, strings.Repeat("y", 8<<10))
	}))
	defer server.Close()

	if err := clientFor(t, server.URL, 1<<20).Ready(context.Background()); err != nil {
		t.Fatal(err)
	}
}
