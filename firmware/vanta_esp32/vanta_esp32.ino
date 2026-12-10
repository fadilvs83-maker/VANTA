#include <OneWire.h>
#include <DallasTemperature.h>

const int ONE_WIRE_BUS = 4;

const int TURBIDITY_PIN = 34; // ADC1 Channel 6
const int TDS_PIN       = 35; // ADC1 Channel 7
const int PH_PIN        = 32; // ADC1 Channel 4

const int TDS_VCC_PIN   = 27;

// Direct connection (no voltage divider resistors installed)
const float TURB_DIVIDER_RATIO = 1.0f;

const float PH_DIVIDER_RATIO = 1.0f;

const float ESP32_VOLTS_PER_BIT = 3.3f / 4095.0f;

// 25 samples spaced ~2.4ms apart spans ~60ms (3 full 50Hz cycles) to reject mains ripple
const int SAMPLE_COUNT = 25;

OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature tempSensor(&oneWire);

void sortArray(float arr[], int size) {
  for (int i = 0; i < size - 1; i++) {
    for (int j = 0; j < size - i - 1; j++) {
      if (arr[j] > arr[j + 1]) {
        float temp = arr[j];
        arr[j] = arr[j + 1];
        arr[j + 1] = temp;
      }
    }
  }
}

float getMedian(float arr[], int size) {
  sortArray(arr, size);
  if (size % 2 == 0) {
    return (arr[size / 2 - 1] + arr[size / 2]) / 2.0f;
  } else {
    return arr[size / 2];
  }
}

float readStabilizedAnalog(int pin, float dividerRatio) {
  // Discard three reads after ADC mux switch to clear residual S/H charge
  analogRead(pin);
  delay(2);
  analogRead(pin);
  delay(2);
  analogRead(pin);
  delay(2);

  float samples[SAMPLE_COUNT];
  for (int i = 0; i < SAMPLE_COUNT; i++) {
    int raw = analogRead(pin);
    samples[i] = (raw * ESP32_VOLTS_PER_BIT) * dividerRatio;
    delayMicroseconds(2400);
  }
  sortArray(samples, SAMPLE_COUNT);
  // Trimmed mean over middle 15 of 25 samples cancels both spike outliers and 50Hz ripple
  float sum = 0.0f;
  int trim = 5;
  int count = SAMPLE_COUNT - (2 * trim);
  for (int i = trim; i < SAMPLE_COUNT - trim; i++) {
    sum += samples[i];
  }
  return sum / (float)count;
}

void setup() {
  Serial.begin(115200);

  pinMode(TDS_VCC_PIN, OUTPUT);
  digitalWrite(TDS_VCC_PIN, LOW);

  tempSensor.begin();

  tempSensor.setResolution(10);
  tempSensor.setWaitForConversion(false);

  analogReadResolution(12);
  analogSetPinAttenuation(TURBIDITY_PIN, ADC_11db);
  analogSetPinAttenuation(TDS_PIN, ADC_11db);
  analogSetPinAttenuation(PH_PIN, ADC_11db);
}

float readTemperatureSample(bool &isValid) {
  if (tempSensor.getDeviceCount() == 0) {
    isValid = false;
    return -127.0f;
  }
  tempSensor.requestTemperatures();

  delay(190);
  float c = tempSensor.getTempCByIndex(0);

  if (c == -127.0f || c == 85.0f || c < -5.0f || c > 70.0f) {
    isValid = false;
    return -127.0f;
  }
  isValid = true;
  return c;
}

void loop() {
  unsigned long startMs = millis();

  bool isTempValid = false;
  float currentTemp = readTemperatureSample(isTempValid);
  int temp_ok = isTempValid ? 1 : 0;

  digitalWrite(TDS_VCC_PIN, LOW);
  delay(10);

  float median_turb_v = readStabilizedAnalog(TURBIDITY_PIN, TURB_DIVIDER_RATIO);
  float median_ph_v   = readStabilizedAnalog(PH_PIN, PH_DIVIDER_RATIO);

  digitalWrite(TDS_VCC_PIN, HIGH);
  delay(300);

  float median_tds_v = readStabilizedAnalog(TDS_PIN, 1.0f);

  digitalWrite(TDS_VCC_PIN, LOW);

  int turb_ok = 0;
  if (median_turb_v >= 0.05f && median_turb_v <= 4.90f) {
    turb_ok = 1;
  }

  int tds_ok = 0;
  if (median_tds_v >= 0.06f && median_tds_v <= 2.40f) {
    tds_ok = 1;
  }

  int ph_ok = 0;
  if (median_ph_v >= 0.10f && median_ph_v <= 3.28f) {
    ph_ok = 1;
  }

  Serial.print("{\"temp_c\":");
  Serial.print(currentTemp, 2);
  Serial.print(",\"turb_v\":");
  Serial.print(median_turb_v, 2);
  Serial.print(",\"tds_v\":");
  Serial.print(median_tds_v, 2);
  Serial.print(",\"ph_v\":");
  Serial.print(median_ph_v, 2);
  Serial.print(",\"ok\":[");
  Serial.print(temp_ok);
  Serial.print(",");
  Serial.print(turb_ok);
  Serial.print(",");
  Serial.print(tds_ok);
  Serial.print(",");
  Serial.print(ph_ok);
  Serial.println("]}");

  unsigned long elapsed = millis() - startMs;
  if (elapsed < 1000) {
    delay(1000 - elapsed);
  }
}
