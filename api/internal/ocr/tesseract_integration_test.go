//go:build tesseract

package ocr

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/png"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

func TestTesseractBinaryOCRSmoke(t *testing.T) {
	if _, err := exec.LookPath("tesseract"); err != nil {
		t.Skip("tesseract not installed")
	}

	imageBytes := adaFixturePNG(t)
	runner := Tesseract{
		Bin:         "tesseract",
		TessdataDir: os.Getenv("PIISSER_TESSDATA_DIR"),
		Timeout:     30 * time.Second,
	}

	result, err := runner.Run(context.Background(), imageBytes)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if err := ValidateASCII(result.Text); err != nil {
		t.Fatalf("ValidateASCII: %v", err)
	}
	if !strings.Contains(string(result.Text), "Ada") {
		t.Fatalf("text %q missing Ada", result.Text)
	}
	if len(result.Tokens) == 0 {
		t.Fatal("expected at least one token")
	}
	if result.Tokens[0].Box.Width <= 0 || result.Tokens[0].Box.Height <= 0 {
		t.Fatalf("token box %#v", result.Tokens[0].Box)
	}
}

var adaGlyphs = map[rune][7][5]bool{
	'A': {
		{false, true, true, true, false},
		{true, false, false, false, true},
		{true, false, false, false, true},
		{true, true, true, true, true},
		{true, false, false, false, true},
		{true, false, false, false, true},
		{false, false, false, false, false},
	},
	'd': {
		{false, false, false, true, true},
		{false, false, false, true, true},
		{false, false, false, true, true},
		{false, false, false, true, true},
		{false, false, false, true, true},
		{false, false, false, true, true},
		{false, false, false, false, false},
	},
	'a': {
		{false, false, false, false, false},
		{false, true, true, true, false},
		{false, false, false, true, false},
		{false, true, true, true, false},
		{false, true, false, false, true},
		{false, false, true, true, true},
		{false, false, false, false, false},
	},
}

func adaFixturePNG(t *testing.T) []byte {
	t.Helper()

	const scale = 12
	const spacing = 2
	text := "Ada"
	width := len(text)*5*scale + (len(text)-1)*spacing*scale + 40
	height := 7*scale + 40
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	white := color.RGBA{255, 255, 255, 255}
	black := color.RGBA{0, 0, 0, 255}
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			img.Set(x, y, white)
		}
	}

	x := 20
	for _, ch := range text {
		glyph, ok := adaGlyphs[ch]
		if !ok {
			t.Fatalf("missing glyph for %q", ch)
		}
		for row := 0; row < 7; row++ {
			for col := 0; col < 5; col++ {
				if !glyph[row][col] {
					continue
				}
				for dy := 0; dy < scale; dy++ {
					for dx := 0; dx < scale; dx++ {
						img.Set(x+col*scale+dx, 20+row*scale+dy, black)
					}
				}
			}
		}
		x += 5*scale + spacing*scale
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}
