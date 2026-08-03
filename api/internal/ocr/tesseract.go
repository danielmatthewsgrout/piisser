package ocr

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"time"
)

var ErrUnavailable = errors.New("ocr unavailable")

type execFunc func(ctx context.Context, name string, args []string) ([]byte, error)

type Tesseract struct {
	Bin         string
	TessdataDir string
	Timeout     time.Duration
	Exec        execFunc
}

func (t Tesseract) Run(ctx context.Context, image []byte) (Result, error) {
	if t.Timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, t.Timeout)
		defer cancel()
	}

	dir, err := os.MkdirTemp("", "piisser-ocr-*")
	if err != nil {
		return Result{}, fmt.Errorf("%w: create temporary directory: %v", ErrUnavailable, err)
	}
	defer os.RemoveAll(dir)

	imageCopy := append([]byte(nil), image...)
	defer clear(imageCopy)
	imagePath := filepath.Join(dir, "image")
	if err := os.WriteFile(imagePath, imageCopy, 0o600); err != nil {
		return Result{}, fmt.Errorf("%w: write image: %v", ErrUnavailable, err)
	}

	bin := t.Bin
	if bin == "" {
		bin = "tesseract"
	}
	args := []string{imagePath, "stdout", "tsv", "-l", "eng"}
	if t.TessdataDir != "" {
		args = append(args, "--tessdata-dir", t.TessdataDir)
	}

	run := t.Exec
	if run == nil {
		run = func(ctx context.Context, name string, args []string) ([]byte, error) {
			return exec.CommandContext(ctx, name, args...).Output()
		}
	}
	output, err := run(ctx, bin, args)
	if err != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return Result{}, context.DeadlineExceeded
		}
		return Result{}, fmt.Errorf("%w: %v", ErrUnavailable, err)
	}

	return ParseTSV(output)
}
