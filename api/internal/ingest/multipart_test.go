package ingest

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

const (
	defaultMaxInput int64 = 1 << 20
	defaultOverhead int64 = 64 << 10
)

func TestReadASCIIAcceptsFormField(t *testing.T) {
	tmp := useEmptyTMPDIR(t)
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		field, err := w.CreateFormField("input")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(field, "hello"); err != nil {
			t.Fatal(err)
		}
	})
	got, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "hello" {
		t.Fatalf("got %q", got)
	}
	assertDirEmpty(t, tmp)
}

func TestReadASCIIAcceptsFilePart(t *testing.T) {
	tmp := useEmptyTMPDIR(t)
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		file, err := w.CreateFormFile("input", "note.txt")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(file, "file-bytes"); err != nil {
			t.Fatal(err)
		}
	})
	got, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "file-bytes" {
		t.Fatalf("got %q", got)
	}
	assertDirEmpty(t, tmp)
}

func TestReadASCIIAcceptsOmittedPartMediaType(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		part, err := w.CreatePart(map[string][]string{
			"Content-Disposition": {`form-data; name="input"`},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(part, "plain"); err != nil {
			t.Fatal(err)
		}
	})
	got, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "plain" {
		t.Fatalf("got %q", got)
	}
}

func TestReadASCIIAcceptsAllowedPartMediaTypes(t *testing.T) {
	for _, mediaType := range []string{"text/plain", "application/octet-stream"} {
		t.Run(mediaType, func(t *testing.T) {
			body, contentType := multipartBody(t, func(w *multipart.Writer) {
				part, err := w.CreatePart(map[string][]string{
					"Content-Disposition": {`form-data; name="input"`},
					"Content-Type":        {mediaType},
				})
				if err != nil {
					t.Fatal(err)
				}
				if _, err := io.WriteString(part, "ok"); err != nil {
					t.Fatal(err)
				}
			})
			got, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != "ok" {
				t.Fatalf("got %q", got)
			}
		})
	}
}

func TestReadASCIIRejectsWrongRequestMediaType(t *testing.T) {
	req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"input":"x"}`))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	_, err := ReadASCII(rec, req, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrUnsupportedMediaType) {
		t.Fatalf("got %v, want ErrUnsupportedMediaType", err)
	}
}

func TestReadASCIIRejectsWrongPartName(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		field, err := w.CreateFormField("payload")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(field, "hello"); err != nil {
			t.Fatal(err)
		}
	})
	_, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrMalformed) {
		t.Fatalf("got %v, want ErrMalformed", err)
	}
}

func TestReadASCIIRejectsMissingPart(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {})
	_, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrMalformed) {
		t.Fatalf("got %v, want ErrMalformed", err)
	}
}

func TestReadASCIIRejectsExtraPart(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		first, err := w.CreateFormField("input")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(first, "one"); err != nil {
			t.Fatal(err)
		}
		second, err := w.CreateFormField("extra")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(second, "two"); err != nil {
			t.Fatal(err)
		}
	})
	_, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrMalformed) {
		t.Fatalf("got %v, want ErrMalformed", err)
	}
}

func TestReadASCIIRejectsEmptyPart(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		field, err := w.CreateFormField("input")
		if err != nil {
			t.Fatal(err)
		}
		_ = field
	})
	_, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrEmpty) {
		t.Fatalf("got %v, want ErrEmpty", err)
	}
}

func TestReadASCIIRejectsNonASCII(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		field, err := w.CreateFormField("input")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := field.Write([]byte("ok\x80bad")); err != nil {
			t.Fatal(err)
		}
	})
	_, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrUnsupportedASCII) {
		t.Fatalf("got %v, want ErrUnsupportedASCII", err)
	}
}

func TestReadASCIIAcceptsControlCharacters(t *testing.T) {
	for _, control := range []byte{'\t', '\n', '\r'} {
		t.Run(fmt.Sprintf("%#x", control), func(t *testing.T) {
			payload := []byte{'a', control, 'b'}
			body, contentType := multipartBody(t, func(w *multipart.Writer) {
				field, err := w.CreateFormField("input")
				if err != nil {
					t.Fatal(err)
				}
				if _, err := field.Write(payload); err != nil {
					t.Fatal(err)
				}
			})
			got, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, payload) {
				t.Fatalf("got %q", got)
			}
		})
	}
}

func TestReadASCIIAcceptsExactOneMiB(t *testing.T) {
	tmp := useEmptyTMPDIR(t)
	payload := bytes.Repeat([]byte{'A'}, int(defaultMaxInput))
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		field, err := w.CreateFormField("input")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := field.Write(payload); err != nil {
			t.Fatal(err)
		}
	})
	got, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if err != nil {
		t.Fatal(err)
	}
	if int64(len(got)) != defaultMaxInput {
		t.Fatalf("len=%d", len(got))
	}
	assertDirEmpty(t, tmp)
}

func TestReadASCIIRejectsOneMiBPlusOne(t *testing.T) {
	tmp := useEmptyTMPDIR(t)
	payload := bytes.Repeat([]byte{'B'}, int(defaultMaxInput)+1)
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		field, err := w.CreateFormField("input")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := field.Write(payload); err != nil {
			t.Fatal(err)
		}
	})
	_, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrTooLarge) {
		t.Fatalf("got %v, want ErrTooLarge", err)
	}
	assertDirEmpty(t, tmp)
}

func TestReadASCIIRejectsExcessiveMultipartHeaders(t *testing.T) {
	tmp := useEmptyTMPDIR(t)
	const maxInput int64 = 1024
	const overhead int64 = 256
	var body bytes.Buffer
	boundary := "boundary"
	huge := strings.Repeat("Z", int(maxInput+overhead+512))
	fmt.Fprintf(&body, "--%s\r\n", boundary)
	fmt.Fprintf(&body, "Content-Disposition: form-data; name=\"input\"\r\n")
	fmt.Fprintf(&body, "X-Huge: %s\r\n\r\n", huge)
	fmt.Fprintf(&body, "tiny\r\n--%s--\r\n", boundary)

	_, err := readRequest(t, &body, "multipart/form-data; boundary="+boundary, maxInput, overhead)
	if !errors.Is(err, ErrTooLarge) {
		t.Fatalf("got %v, want ErrTooLarge", err)
	}
	assertDirEmpty(t, tmp)
}

func TestReadASCIIAcceptsChunkedBody(t *testing.T) {
	tmp := useEmptyTMPDIR(t)
	pr, pw := io.Pipe()
	writer := multipart.NewWriter(pw)
	go func() {
		defer pw.Close()
		field, err := writer.CreateFormField("input")
		if err != nil {
			pw.CloseWithError(err)
			return
		}
		if _, err := io.WriteString(field, "chunked-ok"); err != nil {
			pw.CloseWithError(err)
			return
		}
		if err := writer.Close(); err != nil {
			pw.CloseWithError(err)
		}
	}()

	req := httptest.NewRequest(http.MethodPost, "/", pr)
	req.Header.Set("Content-Type", writer.FormDataContentType())
	req.ContentLength = -1
	req.TransferEncoding = []string{"chunked"}
	rec := httptest.NewRecorder()
	got, err := ReadASCII(rec, req, defaultMaxInput, defaultOverhead)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "chunked-ok" {
		t.Fatalf("got %q", got)
	}
	assertDirEmpty(t, tmp)
}

func TestReadASCIIRejectsUnsupportedPartMediaType(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		part, err := w.CreatePart(map[string][]string{
			"Content-Disposition": {`form-data; name="input"`},
			"Content-Type":        {"application/json"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(part, "{}"); err != nil {
			t.Fatal(err)
		}
	})
	_, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrUnsupportedMediaType) {
		t.Fatalf("got %v, want ErrUnsupportedMediaType", err)
	}
}

func TestReadASCIIPrefersTooLargeOverBadPartMediaType(t *testing.T) {
	tmp := useEmptyTMPDIR(t)
	payload := bytes.Repeat([]byte{'C'}, int(defaultMaxInput)+1)
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		part, err := w.CreatePart(map[string][]string{
			"Content-Disposition": {`form-data; name="input"`},
			"Content-Type":        {"application/json"},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(payload); err != nil {
			t.Fatal(err)
		}
	})
	_, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrTooLarge) {
		t.Fatalf("got %v, want ErrTooLarge", err)
	}
	assertDirEmpty(t, tmp)
}

func TestReadASCIIRejectsDuplicateInputPart(t *testing.T) {
	body, contentType := multipartBody(t, func(w *multipart.Writer) {
		first, err := w.CreateFormField("input")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(first, "one"); err != nil {
			t.Fatal(err)
		}
		second, err := w.CreateFormField("input")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(second, "two"); err != nil {
			t.Fatal(err)
		}
	})
	_, err := readRequest(t, body, contentType, defaultMaxInput, defaultOverhead)
	if !errors.Is(err, ErrMalformed) {
		t.Fatalf("got %v, want ErrMalformed", err)
	}
}

func TestIsASCII(t *testing.T) {
	if !IsASCII([]byte("ok\t\n\r ~")) {
		t.Fatal("expected accepted ASCII")
	}
	if IsASCII([]byte{0x1f}) {
		t.Fatal("expected reject control below tab")
	}
	if IsASCII([]byte{0x7f}) {
		t.Fatal("expected reject DEL")
	}
}

func multipartBody(t *testing.T, build func(*multipart.Writer)) (*bytes.Buffer, string) {
	t.Helper()
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	build(writer)
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return &body, writer.FormDataContentType()
}

func readRequest(t *testing.T, body io.Reader, contentType string, maxInput, overhead int64) ([]byte, error) {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/", body)
	req.Header.Set("Content-Type", contentType)
	return ReadASCII(httptest.NewRecorder(), req, maxInput, overhead)
}

func useEmptyTMPDIR(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("TMPDIR", dir)
	return dir
}

func assertDirEmpty(t *testing.T, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		names := make([]string, 0, len(entries))
		for _, entry := range entries {
			names = append(names, entry.Name())
		}
		t.Fatalf("TMPDIR not empty: %v", names)
	}
}
