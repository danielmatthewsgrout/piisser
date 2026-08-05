package httpapi

import (
	"context"
	"strings"
	"testing"

	"github.com/getkin/kin-openapi/openapi3"
)

func TestOpenAPIDocument(t *testing.T) {
	loader := openapi3.NewLoader()
	doc, err := loader.LoadFromData(openAPIJSON)
	if err != nil {
		t.Fatal(err)
	}
	if err := doc.Validate(context.Background()); err != nil {
		t.Fatalf("validate: %v", err)
	}
	if doc.OpenAPI != "3.1.0" && !strings.HasPrefix(doc.OpenAPI, "3.1") {
		t.Fatalf("openapi version %q", doc.OpenAPI)
	}

	find := doc.Paths.Find("/api/v1/find/ascii")
	if find == nil || find.Post == nil {
		t.Fatal("missing POST /api/v1/find/ascii")
	}
	post := find.Post
	if post.RequestBody == nil || post.RequestBody.Value == nil {
		t.Fatal("missing request body")
	}
	content := post.RequestBody.Value.Content.Get("multipart/form-data")
	if content == nil || content.Schema == nil || content.Schema.Value == nil {
		t.Fatal("missing multipart schema")
	}
	props := content.Schema.Value.Properties
	if props["input"] == nil {
		t.Fatal("missing input field")
	}

	ok := post.Responses.Status(200)
	if ok == nil || ok.Value == nil {
		t.Fatal("missing 200 response")
	}
	jsonContent := ok.Value.Content.Get("application/json")
	if jsonContent == nil || jsonContent.Schema == nil || jsonContent.Schema.Value == nil {
		t.Fatal("missing 200 json schema")
	}
	respProps := jsonContent.Schema.Value.Properties
	for _, name := range []string{"input_hash", "bytes_processed", "elapsed_time_ms", "detected_entities"} {
		if respProps[name] == nil {
			t.Fatalf("missing response field %s", name)
		}
	}

	entitySchema := respProps["detected_entities"].Value.Items.Value
	subType := entitySchema.Properties["sub_type"]
	if subType == nil || subType.Value == nil {
		t.Fatal("missing sub_type")
	}
	enums := map[string]bool{}
	for _, v := range subType.Value.Enum {
		enums[v.(string)] = true
	}
	for _, want := range []string{
		"person", "address", "email", "phone", "ip_address", "payment_card",
		"ssn", "date_of_birth", "passport", "drivers_license", "iban",
		"username", "url", "api_secret", "mild", "strong", "slur",
	} {
		if !enums[want] {
			t.Fatalf("missing subtype enum %s", want)
		}
	}

	typeEnum := map[string]bool{}
	for _, v := range entitySchema.Properties["type"].Value.Enum {
		typeEnum[v.(string)] = true
	}
	for _, want := range []string{"pii", "secret", "profanity"} {
		if !typeEnum[want] {
			t.Fatalf("missing type enum %s", want)
		}
	}
	if entitySchema.Properties["confidence"] == nil || entitySchema.Properties["confidence"].Value == nil {
		t.Fatal("missing confidence")
	}
	required := map[string]bool{}
	for _, name := range entitySchema.Required {
		required[name] = true
	}
	if !required["confidence"] {
		t.Fatal("confidence must be required")
	}

	startDesc := entitySchema.Properties["start"].Value.Description
	endDesc := entitySchema.Properties["end"].Value.Description
	if !strings.Contains(strings.ToLower(startDesc+endDesc), "half-open") {
		t.Fatalf("expected half-open offset description, got %q %q", startDesc, endDesc)
	}

	hashDesc := respProps["input_hash"].Value.Description + entitySchema.Properties["entity_hash"].Value.Description
	if !strings.Contains(strings.ToLower(hashDesc), "hmac") {
		t.Fatalf("expected HMAC wording in hash descriptions: %q", hashDesc)
	}

	for _, code := range []string{"400", "413", "415", "422", "429", "502", "503", "504"} {
		if post.Responses.Status(statusCode(code)) == nil {
			t.Fatalf("missing status %s", code)
		}
	}

	image := doc.Paths.Find("/api/v1/find/image")
	if image == nil || image.Post == nil {
		t.Fatal("missing POST /api/v1/find/image")
	}
	imageOK := image.Post.Responses.Status(200)
	if imageOK == nil || imageOK.Value == nil {
		t.Fatal("missing image 200 response")
	}
	imageJSON := imageOK.Value.Content.Get("application/json")
	if imageJSON == nil || imageJSON.Schema == nil || imageJSON.Schema.Value == nil {
		t.Fatal("missing image response schema")
	}
	imageProps := imageJSON.Schema.Value.Properties
	for _, name := range []string{"ocr_hash", "bytes_processed", "elapsed_time_ms", "detected_entities"} {
		if imageProps[name] == nil {
			t.Fatalf("missing image response field %s", name)
		}
	}
	imageEntity := imageProps["detected_entities"].Value.Items.Value
	if imageEntity.Properties["box"] == nil {
		t.Fatal("missing image entity box")
	}
	if imageEntity.Properties["confidence"] == nil {
		t.Fatal("missing image entity confidence")
	}
	if imageEntity.Properties["text"] != nil {
		t.Fatal("image response must not contain OCR text")
	}

	if doc.Paths.Find("/api/v1/openapi.json") == nil {
		t.Fatal("missing openapi path")
	}
	if doc.Paths.Find("/api/v1/docs") == nil && doc.Paths.Find("/api/v1/docs/") == nil {
		t.Fatal("missing docs path")
	}
	if doc.Paths.Find("/health/live") == nil {
		t.Fatal("missing live path")
	}
	if doc.Paths.Find("/health/ready") == nil {
		t.Fatal("missing ready path")
	}

	raw := string(openAPIJSON)
	for _, leak := range []string{"password", "secret_key", "4111", "@gmail.com", "555-01"} {
		if strings.Contains(strings.ToLower(raw), leak) {
			t.Fatalf("openapi example looks like personal data: %q", leak)
		}
	}
}

func statusCode(code string) int {
	switch code {
	case "400":
		return 400
	case "413":
		return 413
	case "415":
		return 415
	case "422":
		return 422
	case "429":
		return 429
	case "502":
		return 502
	case "503":
		return 503
	case "504":
		return 504
	default:
		return 0
	}
}
