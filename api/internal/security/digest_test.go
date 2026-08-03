package security

import (
	"bytes"
	"strings"
	"testing"
)

func TestNewDigesterRejectsShortKey(t *testing.T) {
	_, err := NewDigester(bytes.Repeat([]byte{1}, 31))
	if err == nil {
		t.Fatal("expected short key error")
	}
}

func TestSumMatchesPublishedHMACSHA256Vector(t *testing.T) {
	key := bytes.Repeat([]byte{0xaa}, 131)
	digester, err := NewDigester(key)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { digester.Close() })

	got := digester.Sum([]byte("Test Using Larger Than Block-Size Key - Hash Key First"))
	want := "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
	if got != want {
		t.Fatalf("got %q want %q", got, want)
	}
	if len(got) != 64 {
		t.Fatalf("digest length %d, want 64", len(got))
	}
	if got != strings.ToLower(got) {
		t.Fatalf("digest is not lowercase: %q", got)
	}
}

func TestSumIsDeterministic(t *testing.T) {
	digester, err := NewDigester(bytes.Repeat([]byte{7}, 32))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { digester.Close() })

	first := digester.Sum([]byte("same input"))
	second := digester.Sum([]byte("same input"))
	if first != second {
		t.Fatalf("digests differ: %q vs %q", first, second)
	}
}

func TestNewDigesterCopiesKey(t *testing.T) {
	key := bytes.Repeat([]byte{9}, 32)
	digester, err := NewDigester(key)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { digester.Close() })

	key[0] = 0
	unchanged := digester.Sum([]byte("payload"))
	other, err := NewDigester(bytes.Repeat([]byte{9}, 32))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { other.Close() })
	want := other.Sum([]byte("payload"))
	if unchanged != want {
		t.Fatal("digester retained caller key storage")
	}
}

func TestCloseClearsKeyAndPreventsSum(t *testing.T) {
	digester, err := NewDigester(bytes.Repeat([]byte{0xab}, 32))
	if err != nil {
		t.Fatal(err)
	}
	retained := digester.key
	digester.Close()
	for i, b := range retained {
		if b != 0 {
			t.Fatalf("key byte %d not cleared: %#x", i, b)
		}
	}

	defer func() {
		if recover() == nil {
			t.Fatal("expected Sum after Close to panic")
		}
	}()
	_ = digester.Sum([]byte("nope"))
}

func TestClearZeroesEveryByte(t *testing.T) {
	data := []byte("secret-value")
	Clear(data)
	for i, b := range data {
		if b != 0 {
			t.Fatalf("byte %d not zero: %#x", i, b)
		}
	}
}
