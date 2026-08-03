package ocr

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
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

	imageCopy := append([]byte(nil), image...)
	defer clear(imageCopy)

	bin := t.Bin
	if bin == "" {
		bin = "tesseract"
	}
	args := []string{"stdin", "stdout", "tsv", "-l", "eng"}
	if t.TessdataDir != "" {
		args = append(args, "--tessdata-dir", t.TessdataDir)
	}

	run := t.Exec
	if run == nil {
		run = func(ctx context.Context, name string, args []string) ([]byte, error) {
			cmd := exec.CommandContext(ctx, name, args...)
			cmd.Stdin = bytes.NewReader(imageCopy)
			return cmd.Output()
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
