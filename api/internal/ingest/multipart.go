package ingest

import (
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
)

var (
	ErrMalformed            = errors.New("malformed multipart")
	ErrEmpty                = errors.New("empty input")
	ErrTooLarge             = errors.New("input too large")
	ErrUnsupportedMediaType = errors.New("unsupported media type")
	ErrUnsupportedASCII     = errors.New("unsupported ascii")
)

func ReadASCII(w http.ResponseWriter, r *http.Request, maxInput, overhead int64) ([]byte, error) {
	mediaType, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mediaType != "multipart/form-data" {
		return nil, ErrUnsupportedMediaType
	}
	boundary := params["boundary"]
	if boundary == "" {
		return nil, ErrMalformed
	}

	body := http.MaxBytesReader(w, r.Body, maxInput+overhead)
	reader := multipart.NewReader(body, boundary)

	var input []byte
	found := false
	for {
		part, err := reader.NextPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, mapReadError(err)
		}

		err = func() error {
			defer part.Close()
			if part.FormName() != "input" {
				return ErrMalformed
			}
			if found {
				return ErrMalformed
			}
			if err := validatePartMediaType(part); err != nil {
				return err
			}
			data, err := io.ReadAll(io.LimitReader(part, maxInput+1))
			if err != nil {
				return mapReadError(err)
			}
			if int64(len(data)) > maxInput {
				return ErrTooLarge
			}
			input = data
			found = true
			return nil
		}()
		if err != nil {
			return nil, err
		}
	}

	if !found {
		return nil, ErrMalformed
	}
	if len(input) == 0 {
		return nil, ErrEmpty
	}
	if !IsASCII(input) {
		return nil, ErrUnsupportedASCII
	}
	return input, nil
}

func validatePartMediaType(part *multipart.Part) error {
	raw := part.Header.Get("Content-Type")
	if raw == "" {
		return nil
	}
	mediaType, _, err := mime.ParseMediaType(raw)
	if err != nil {
		return ErrUnsupportedMediaType
	}
	switch mediaType {
	case "text/plain", "application/octet-stream":
		return nil
	default:
		return ErrUnsupportedMediaType
	}
}

func mapReadError(err error) error {
	var maxBytesError *http.MaxBytesError
	if errors.As(err, &maxBytesError) {
		return ErrTooLarge
	}
	if errors.Is(err, multipart.ErrMessageTooLarge) {
		return ErrTooLarge
	}
	return ErrMalformed
}
