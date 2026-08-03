package domain

type EntityType string
type SubType string
type Source string

const (
	EntityTypePII    EntityType = "pii"
	EntityTypeSecret EntityType = "secret"
)

const (
	SubTypePerson         SubType = "person"
	SubTypeAddress        SubType = "address"
	SubTypeEmail          SubType = "email"
	SubTypePhone          SubType = "phone"
	SubTypeIPAddress      SubType = "ip_address"
	SubTypePaymentCard    SubType = "payment_card"
	SubTypeSSN            SubType = "ssn"
	SubTypeDateOfBirth    SubType = "date_of_birth"
	SubTypePassport       SubType = "passport"
	SubTypeDriversLicense SubType = "drivers_license"
	SubTypeIBAN           SubType = "iban"
	SubTypeUsername       SubType = "username"
	SubTypeURL            SubType = "url"
	SubTypeAPISecret      SubType = "api_secret"
)

const (
	SourceRegex Source = "regex"
	SourceModel Source = "model"
)

type Candidate struct {
	Type       EntityType
	SubType    SubType
	Start      int
	End        int
	Source     Source
	Priority   int
	Confidence float64
}

type DetectedEntity struct {
	Type       EntityType `json:"type"`
	SubType    SubType    `json:"sub_type"`
	Start      int        `json:"start"`
	End        int        `json:"end"`
	EntityHash string     `json:"entity_hash"`
}

type Response struct {
	InputHash        string           `json:"input_hash"`
	BytesProcessed   int              `json:"bytes_processed"`
	ElapsedTimeMs    int64            `json:"elapsed_time_ms"`
	DetectedEntities []DetectedEntity `json:"detected_entities"`
}

type Box struct {
	X      int `json:"x"`
	Y      int `json:"y"`
	Width  int `json:"width"`
	Height int `json:"height"`
}

type ImageDetectedEntity struct {
	Type       EntityType `json:"type"`
	SubType    SubType    `json:"sub_type"`
	EntityHash string     `json:"entity_hash"`
	Box        Box        `json:"box"`
}

type ImageResponse struct {
	OCRHash          string                `json:"ocr_hash"`
	BytesProcessed   int                   `json:"bytes_processed"`
	ElapsedTimeMs    int64                 `json:"elapsed_time_ms"`
	DetectedEntities []ImageDetectedEntity `json:"detected_entities"`
}
