package ocr

import (
	"testing"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

func TestMapEntitiesUnionsOverlappingBoxes(t *testing.T) {
	tokens := []Token{
		{Text: "Ada", Start: 0, End: 3, Box: domain.Box{X: 10, Y: 20, Width: 40, Height: 12}},
		{Text: "Lovelace", Start: 4, End: 12, Box: domain.Box{X: 55, Y: 20, Width: 70, Height: 12}},
	}
	entities := []domain.DetectedEntity{{
		Type: domain.EntityTypePII, SubType: domain.SubTypePerson,
		Start: 0, End: 12, EntityHash: "hh",
	}}
	got := MapEntities(tokens, entities)
	if len(got) != 1 {
		t.Fatalf("%#v", got)
	}
	if got[0].Box != (domain.Box{X: 10, Y: 20, Width: 115, Height: 12}) {
		t.Fatalf("box %#v", got[0].Box)
	}
}

func TestMapEntitiesDropsUnmapped(t *testing.T) {
	got := MapEntities(nil, []domain.DetectedEntity{{Start: 0, End: 1, EntityHash: "x"}})
	if len(got) != 0 {
		t.Fatalf("%#v", got)
	}
}
