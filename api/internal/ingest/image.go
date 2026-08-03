package ingest

import (
	"bytes"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
)

func ReadImage(w http.ResponseWriter, r *http.Request, maxImage, overhead int64) ([]byte, error) {
	mediaType, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mediaType != "multipart/form-data" {
		return nil, ErrUnsupportedMediaType
	}
	boundary := params["boundary"]
	if boundary == "" {
		return nil, ErrMalformed
	}

	body := http.MaxBytesReader(w, r.Body, maxImage+overhead)
	reader := multipart.NewReader(body, boundary)

	var input []byte
	var declaredType string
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
			if part.FormName() != "input" || found {
				return ErrMalformed
			}
			data, err := io.ReadAll(io.LimitReader(part, maxImage+1))
			if err != nil {
				return mapReadError(err)
			}
			if int64(len(data)) > maxImage {
				return ErrTooLarge
			}
			declaredType, err = imagePartMediaType(part)
			if err != nil {
				return err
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
	sniffedType, ok := sniffImage(input)
	if !ok || (declaredType != "" && declaredType != sniffedType) {
		return nil, ErrUnsupportedMediaType
	}
	return input, nil
}

func imagePartMediaType(part *multipart.Part) (string, error) {
	raw := part.Header.Get("Content-Type")
	if raw == "" {
		return "", nil
	}
	mediaType, _, err := mime.ParseMediaType(raw)
	if err != nil {
		return "", ErrUnsupportedMediaType
	}
	switch mediaType {
	case "image/png", "image/jpeg", "image/webp":
		return mediaType, nil
	default:
		return "", ErrUnsupportedMediaType
	}
}

func sniffImage(data []byte) (string, bool) {
	switch {
	case len(data) >= 8 && bytes.Equal(data[:8], []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}):
		return "image/png", true
	case len(data) >= 3 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff:
		return "image/jpeg", true
	case len(data) >= 12 && string(data[:4]) == "RIFF" && string(data[8:12]) == "WEBP":
		return "image/webp", true
	default:
		return "", false
	}
}
