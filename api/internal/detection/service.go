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

type ProfanityDetector interface {
	Find(input []byte) []domain.Candidate
}

type Service struct {
	regex     RegexDetector
	model     ModelDetector
	profanity ProfanityDetector
	digester  *security.Digester
}

func NewService(regex RegexDetector, model ModelDetector, profanity ProfanityDetector, digester *security.Digester) *Service {
	return &Service{regex: regex, model: model, profanity: profanity, digester: digester}
}

func (s *Service) Detect(ctx context.Context, input []byte) (domain.Response, error) {
	regexHits := s.regex.Find(input)
	modelHits, err := s.model.Detect(ctx, input)
	if err != nil {
		return domain.Response{}, err
	}
	var profanityHits []domain.Candidate
	if s.profanity != nil {
		profanityHits = s.profanity.Find(input)
	}

	merged := Merge(append(append(append([]domain.Candidate{}, regexHits...), modelHits...), profanityHits...))
	entities := make([]domain.DetectedEntity, 0, len(merged))
	for _, c := range merged {
		entities = append(entities, domain.DetectedEntity{
			Type:       c.Type,
			SubType:    c.SubType,
			Start:      c.Start,
			End:        c.End,
			EntityHash: s.digester.Sum(input[c.Start:c.End]),
			Confidence: c.Confidence,
		})
	}

	return domain.Response{
		InputHash:        s.digester.Sum(input),
		BytesProcessed:   len(input),
		ElapsedTimeMs:    0,
		DetectedEntities: entities,
	}, nil
}
