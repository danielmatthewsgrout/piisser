package ocr

import (
	"context"
	"errors"
	"os"
	"slices"
	"testing"
	"time"
)

var pngHeader = []byte{0x89, 0x50, 0x4e, 0x47}

func TestTesseractRunParsesStdoutTSV(t *testing.T) {
	runner := Tesseract{
		Bin:         "tesseract",
		TessdataDir: "/tessdata",
		Timeout:     time.Second,
		Exec: func(_ context.Context, name string, args []string) ([]byte, error) {
			if name != "tesseract" {
				t.Fatalf("name %q", name)
			}
			if len(args) == 0 || args[0] != "stdin" {
				t.Fatalf("input argument %q, want stdin", args)
			}
			for _, expected := range []string{"stdout", "tsv", "-l", "eng", "--tessdata-dir", "/tessdata"} {
				if !slices.Contains(args, expected) {
					t.Fatalf("args %q missing %q", args, expected)
				}
			}
			return []byte(sampleTSV), nil
		},
	}

	result, err := runner.Run(context.Background(), pngHeader)
	if err != nil {
		t.Fatal(err)
	}
	if string(result.Text) != "Ada Lovelace" {
		t.Fatalf("text %q", result.Text)
	}
}

func TestTesseractRunMissingBinaryReturnsUnavailable(t *testing.T) {
	runner := Tesseract{
		Bin: "tesseract",
		Exec: func(context.Context, string, []string) ([]byte, error) {
			return nil, os.ErrNotExist
		},
	}

	_, err := runner.Run(context.Background(), pngHeader)
	if !errors.Is(err, ErrUnavailable) {
		t.Fatalf("error %v", err)
	}
}
