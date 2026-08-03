package ocr

import "context"

type Runner interface {
	Run(ctx context.Context, image []byte) (Result, error)
}
