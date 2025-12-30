import serial
import time

PORT = 'COM5'  
BAUDRATE = 9600
FICHIER_CSV = 'donnees_iot.csv'

print("🔌 Connexion à l'Arduino...")

try:
    arduino = serial.Serial(PORT, BAUDRATE, timeout=1)
    time.sleep(3)
    print(f"✅ Connecté à {PORT}")
except Exception as e:
    print(f"❌ Erreur de connexion : {e}")
    print("\n💡 Solutions :")
    print("1. Vérifiez le port COM dans Arduino IDE")
    print("2. Fermez Arduino IDE et le Moniteur Série")
    exit()

print(f"📊 Collecte en cours vers '{FICHIER_CSV}'")
print("⏹️  Appuyez sur Ctrl+C pour arrêter\n")

try:
    with open(FICHIER_CSV, 'a', encoding='utf-8') as f:
        compteur = 0
        while True:
            if arduino.in_waiting > 0:
                ligne = arduino.readline().decode('utf-8', errors='ignore').strip()
                
                if ligne:
                    print(f"[{compteur}] {ligne}")
                    f.write(ligne + '\n')
                    f.flush()
                    compteur += 1
                    
except KeyboardInterrupt:
    print(f"\n\n⏹️  Collecte arrêtée")
    print(f"✅ {compteur} lignes enregistrées dans '{FICHIER_CSV}'")
    arduino.close()
    
except Exception as e:
    print(f"❌ Erreur : {e}")
    arduino.close()