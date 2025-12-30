#include <DHT.h>
#include <Servo.h>

#define DHTPIN 2
#define DHTTYPE DHT11
#define SERVO_PIN 8

DHT dht(DHTPIN, DHTTYPE);
Servo myServo;

unsigned long tempsDemarrage = 0;

void setup() {
  Serial.begin(9600);
  dht.begin();
  myServo.attach(SERVO_PIN);
  myServo.write(90);
  tempsDemarrage = millis();

  // En-tête CSV - TRÈS IMPORTANT pour Python
  Serial.println("timestamp,temperature,humidite,position_fenetre,action");
}

void loop() {
  float humidite = dht.readHumidity();
  float temperature = dht.readTemperature();

  if (isnan(humidite) || isnan(temperature)) {
    Serial.println("ERROR,NaN,NaN,NaN,erreur_capteur");
    delay(2000);
    return;
  }

  // Logique de décision améliorée
  int positionFenetre;
  String action;

  if (temperature > 30 /*|| humidite > 70*/) {
    positionFenetre = 0;  // OUVERTURE
    action = "ouverture";
    }
    else if (temperature < 20 /*&& humidite < 40*/) {
      positionFenetre = 90;  // FERMETURE
      action = "fermeture";
    }
    else {
      positionFenetre = 45;  // ENTRE-DEUX / ventilation
      action = "ventilation";
    }

    myServo.write(positionFenetre);

    // Format CSV pour Python
    unsigned long temps = (millis() - tempsDemarrage) / 1000;
    Serial.print(temps);
    Serial.print(",");
    Serial.print(temperature, 1);
    Serial.print(",");
    Serial.print(humidite, 1);
    Serial.print(",");
    Serial.print(positionFenetre);
    Serial.print(",");
    Serial.println(action);

    delay(2000);
  }
