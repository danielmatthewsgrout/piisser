package profanity

import "testing"

func TestNormalizeStripsSeparatorsAndFoldsLeet(t *testing.T) {
	tests := []struct {
		in, want string
	}{
		{"F-u_ck", "fuck"},
		{"f u c k", "fuck"},
		{"sh1t", "shit"},
		{"@$5", "ass"},
		{"Hell", "hell"},
	}
	for _, tt := range tests {
		if got := Normalize(tt.in); got != tt.want {
			t.Fatalf("Normalize(%q)=%q want %q", tt.in, got, tt.want)
		}
	}
}
