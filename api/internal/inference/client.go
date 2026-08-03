package inference

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/url"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

const readyDiscardLimit = 4 << 10

var (
	ErrUnavailable     = errors.New("inference unavailable")
	ErrInvalidResponse = errors.New("invalid inference response")
)

type Client struct {
	baseURL          *url.URL
	httpClient       *http.Client
	maxResponseBytes int64
}

type inferResponse struct {
	Entities []inferEntity `json:"entities"`
}

type inferEntity struct {
	SubType    string  `json:"sub_type"`
	Start      int     `json:"start"`
	End        int     `json:"end"`
	Confidence float64 `json:"confidence"`
}

func NewClient(baseURL *url.URL, client *http.Client, maxResponseBytes int64) *Client {
	return &Client{
		baseURL:          baseURL,
		httpClient:       client,
		maxResponseBytes: maxResponseBytes,
	}
}

func (c *Client) Detect(ctx context.Context, input []byte) ([]domain.Candidate, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.resolve("/infer"), bytes.NewReader(input))
	if err != nil {
		return nil, ErrUnavailable
	}
	req.Header.Set("Content-Type", "application/octet-stream")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return nil, err
		}
		return nil, ErrUnavailable
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		io.Copy(io.Discard, io.LimitReader(resp.Body, c.maxResponseBytes+1))
		return nil, ErrUnavailable
	}

	limited := io.LimitReader(resp.Body, c.maxResponseBytes+1)
	body, err := io.ReadAll(limited)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return nil, err
		}
		return nil, ErrInvalidResponse
	}
	if int64(len(body)) > c.maxResponseBytes {
		return nil, ErrInvalidResponse
	}

	dec := json.NewDecoder(bytes.NewReader(body))
	dec.DisallowUnknownFields()
	var decoded inferResponse
	if err := dec.Decode(&decoded); err != nil {
		return nil, ErrInvalidResponse
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return nil, ErrInvalidResponse
	}

	candidates := make([]domain.Candidate, 0, len(decoded.Entities))
	for _, entity := range decoded.Entities {
		candidate, err := mapEntity(entity, len(input))
		if err != nil {
			return nil, err
		}
		candidates = append(candidates, candidate)
	}
	return candidates, nil
}

func (c *Client) Ready(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.resolve("/health/ready"), nil)
	if err != nil {
		return ErrUnavailable
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return err
		}
		return ErrUnavailable
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, io.LimitReader(resp.Body, readyDiscardLimit))
	if resp.StatusCode != http.StatusOK {
		return ErrUnavailable
	}
	return nil
}

func (c *Client) resolve(path string) string {
	return c.baseURL.ResolveReference(&url.URL{Path: path}).String()
}

func mapEntity(entity inferEntity, inputLen int) (domain.Candidate, error) {
	subType, err := mapSubType(entity.SubType)
	if err != nil {
		return domain.Candidate{}, err
	}
	if entity.Start < 0 || entity.End < 0 || entity.Start > entity.End || entity.End > inputLen {
		return domain.Candidate{}, ErrInvalidResponse
	}
	if err := validateConfidence(entity.Confidence); err != nil {
		return domain.Candidate{}, err
	}
	return domain.Candidate{
		Type:       domain.EntityTypePII,
		SubType:    subType,
		Start:      entity.Start,
		End:        entity.End,
		Source:     domain.SourceModel,
		Priority:   0,
		Confidence: entity.Confidence,
	}, nil
}

func mapSubType(value string) (domain.SubType, error) {
	switch value {
	case string(domain.SubTypePerson):
		return domain.SubTypePerson, nil
	case string(domain.SubTypeAddress):
		return domain.SubTypeAddress, nil
	case string(domain.SubTypeEmail):
		return domain.SubTypeEmail, nil
	case string(domain.SubTypePhone):
		return domain.SubTypePhone, nil
	case string(domain.SubTypeIPAddress):
		return domain.SubTypeIPAddress, nil
	case string(domain.SubTypePaymentCard):
		return domain.SubTypePaymentCard, nil
	case string(domain.SubTypeSSN):
		return domain.SubTypeSSN, nil
	case string(domain.SubTypeDateOfBirth):
		return domain.SubTypeDateOfBirth, nil
	case string(domain.SubTypePassport):
		return domain.SubTypePassport, nil
	case string(domain.SubTypeDriversLicense):
		return domain.SubTypeDriversLicense, nil
	case string(domain.SubTypeIBAN):
		return domain.SubTypeIBAN, nil
	case string(domain.SubTypeUsername):
		return domain.SubTypeUsername, nil
	case string(domain.SubTypeURL):
		return domain.SubTypeURL, nil
	default:
		return "", ErrInvalidResponse
	}
}

func validateConfidence(value float64) error {
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 || value > 1 {
		return ErrInvalidResponse
	}
	return nil
}
