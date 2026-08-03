package ocr

import "testing"

const sampleTSV = `level	page_num	block_num	par_num	line_num	word_num	left	top	width	height	conf	text
5	1	1	1	1	1	10	20	40	12	95	Ada
5	1	1	1	1	2	55	20	70	12	96	Lovelace
`

func TestParseTSVBuildsTextAndSpans(t *testing.T) {
	result, err := ParseTSV([]byte(sampleTSV))
	if err != nil {
		t.Fatal(err)
	}
	if string(result.Text) != "Ada Lovelace" {
		t.Fatalf("text %q", result.Text)
	}
	if result.Tokens[0].Start != 0 || result.Tokens[0].End != 3 {
		t.Fatalf("token0 %#v", result.Tokens[0])
	}
	if result.Tokens[1].Start != 4 || result.Tokens[1].End != 12 {
		t.Fatalf("token1 %#v", result.Tokens[1])
	}
}

func TestParseTSVSkipsWordsWithNegativeOneConfidence(t *testing.T) {
	tsv := `level	page_num	block_num	par_num	line_num	word_num	left	top	width	height	conf	text
5	1	1	1	1	1	10	20	40	12	-1	ignored
5	1	1	1	1	2	55	20	70	12	96	Lovelace
`

	result, err := ParseTSV([]byte(tsv))
	if err != nil {
		t.Fatal(err)
	}
	if string(result.Text) != "Lovelace" {
		t.Fatalf("text %q", result.Text)
	}
	if len(result.Tokens) != 1 {
		t.Fatalf("tokens %#v", result.Tokens)
	}
}
