package ingest

import (
	"bytes"
	"errors"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestReadImageAcceptsPNG(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		part, err := w.CreatePart(map[string][]string{
			"Content-Disposition": {`form-data; name="input"`},
			"Content-Type":        {"image/png"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(pngHeader); err != nil {
			t.Fatal(err)
		}
	})

	got, err := readImageRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, pngHeader) {
		t.Fatalf("got %x", got)
	}
}

func TestReadImageSniffsJPEGWhenTypeOmitted(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		part, err := w.CreatePart(map[string][]string{
			"Content-Disposition": {`form-data; name="input"`},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(jpegHeader); err != nil {
			t.Fatal(err)
		}
	})

	got, err := readImageRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, jpegHeader) {
		t.Fatalf("got %x", got)
	}
}

func TestReadImageRejectsGIF(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		part, err := w.CreatePart(map[string][]string{
			"Content-Disposition": {`form-data; name="input"`},
			"Content-Type":        {"image/gif"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write([]byte("GIF89a")); err != nil {
			t.Fatal(err)
		}
	})

	_, err := readImageRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrUnsupportedMediaType) {
		t.Fatalf("got %v, want ErrUnsupportedMediaType", err)
	}
}

func TestReadImageRejectsTooLarge(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		part, err := w.CreatePart(map[string][]string{
			"Content-Disposition": {`form-data; name="input"`},
			"Content-Type":        {"image/png"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(append(pngHeader, 0)); err != nil {
			t.Fatal(err)
		}
	})

	_, err := readImageRequest(t, body, contentType, int64(len(pngHeader)), defaultOverhead)
	if !errors.Is(err, ErrTooLarge) {
		t.Fatalf("got %v, want ErrTooLarge", err)
	}
}

func TestReadImageRejectsDeclaredTypeThatDoesNotMatchContent(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		part, err := w.CreatePart(map[string][]string{
			"Content-Disposition": {`form-data; name="input"`},
			"Content-Type":        {"image/jpeg"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(pngHeader); err != nil {
			t.Fatal(err)
		}
	})

	_, err := readImageRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrUnsupportedMediaType) {
		t.Fatalf("got %v, want ErrUnsupportedMediaType", err)
	}
}

var (
	pngHeader  = []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}
	jpegHeader = []byte{0xff, 0xd8, 0xff, 0xd9}
)

func readImageRequest(t *testing.T, body *bytes.Buffer, contentType string, maxImage, overhead int64) ([]byte, error) {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/", body)
	req.Header.Set("Content-Type", contentType)
	return ReadImage(httptest.NewRecorder(), req, maxImage, overhead)
}
