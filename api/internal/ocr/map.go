package ocr

import "github.com/danielmatthewsgrout/piisser/api/internal/domain"

func MapEntities(tokens []Token, entities []domain.DetectedEntity) []domain.ImageDetectedEntity {
	mapped := make([]domain.ImageDetectedEntity, 0, len(entities))
	for _, entity := range entities {
		var box domain.Box
		found := false
		for _, token := range tokens {
			if token.End <= entity.Start || token.Start >= entity.End {
				continue
			}
			if !found {
				box = token.Box
				found = true
				continue
			}
			box = union(box, token.Box)
		}
		if found {
			mapped = append(mapped, domain.ImageDetectedEntity{
				Type:       entity.Type,
				SubType:    entity.SubType,
				EntityHash: entity.EntityHash,
				Confidence: entity.Confidence,
				Box:        box,
			})
		}
	}
	return mapped
}

func union(first, second domain.Box) domain.Box {
	minX := min(first.X, second.X)
	minY := min(first.Y, second.Y)
	maxX := max(first.X+first.Width, second.X+second.Width)
	maxY := max(first.Y+first.Height, second.Y+second.Height)
	return domain.Box{X: minX, Y: minY, Width: maxX - minX, Height: maxY - minY}
}
