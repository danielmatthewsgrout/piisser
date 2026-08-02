package detection

import (
	"context"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
	"github.com/danielmatthewsgrout/piisser/api/internal/security"
)

type RegexDetector interface {
	Find(input []byte) []domain.Candidate
}

type ModelDetector interface {
	Detect(ctx context.Context, input []byte) ([]domain.Candidate, error)
}

type Service struct {
	regex    RegexDetector
	model    ModelDetector
	digester *security.Digester
}

func NewService(regex RegexDetector, model ModelDetector, digester *security.Digester) *Service {
	return &Service{regex: regex, model: model, digester: digester}
}

func (s *Service) Detect(ctx context.Context, input []byte) (domain.Response, error) {
	regexHits := s.regex.Find(input)
	modelHits, err := s.model.Detect(ctx, input)
	if err != nil {
		return domain.Response{}, err
	}

	merged := Merge(append(append([]domain.Candidate{}, regexHits...), modelHits...))
	entities := make([]domain.DetectedEntity, 0, len(merged))
	for _, c := range merged {
		entities = append(entities, domain.DetectedEntity{
			Type:       c.Type,
			SubType:    c.SubType,
			Start:      c.Start,
			End:        c.End,
			EntityHash: s.digester.Sum(input[c.Start:c.End]),
		})
	}

	return domain.Response{
		InputHash:        s.digester.Sum(input),
		BytesProcessed:   len(input),
		ElapsedTimeMs:    0,
		DetectedEntities: entities,
	}, nil
}
