package ocr

import (
	"errors"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
	"github.com/danielmatthewsgrout/piisser/api/internal/ingest"
)

var ErrInvalidTSV = errors.New("invalid tsv")

type Token struct {
	Text       string
	Start, End int
	Box        domain.Box
}

type Result struct {
	Text   []byte
	Tokens []Token
}

func ValidateASCII(text []byte) error {
	if !ingest.IsASCII(text) {
		return ingest.ErrUnsupportedASCII
	}
	return nil
}
