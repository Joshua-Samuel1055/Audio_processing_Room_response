import os
import csv
import glob
import random

# Root directories for both datasets
ROOT_DIRS = [
    r"E:\Hackathon\ACE_Corpus_RIRN_Mobile-20250825T193648Z-1-001\ACE_Corpus_RIRN_Mobile",
    r"E:\Hackathon\ACE_Corpus_RIRN_Single-20250825T193537Z-1-001\ACE_Corpus_RIRN_Single",
]

OUTPUT_TRAIN = r"E:\Hackathon\train.csv"
OUTPUT_VAL = r"E:\Hackathon\val.csv"

# Noise types we expect
NOISE_TYPES = ["Ambient", "Babble", "Fan"]

def find_rir(folder):
    """Find the RIR file in the folder"""
    rir_files = glob.glob(os.path.join(folder, "*_RIR.wav"))
    return rir_files[0] if rir_files else None

def collect_samples():
    rows = []
    for ROOT_DIR in ROOT_DIRS:
        for root, dirs, files in os.walk(ROOT_DIR):
            for noise_type in NOISE_TYPES:
                noise_files = glob.glob(os.path.join(root, f"*Noise_{noise_type}.wav"))

                for nf in noise_files:
                    rir_file = find_rir(root)
                    if rir_file:
                        clean_ref = None
                        candidates = glob.glob(os.path.join(root, "*Clean*.wav"))
                        if candidates:
                            clean_ref = candidates[0]

                        rows.append([nf, rir_file, clean_ref if clean_ref else "None"])
                    else:
                        print(f"⚠️ No RIR found for {nf}")
    return rows

def split_and_save(rows, train_path, val_path, split_ratio=0.8):
    random.shuffle(rows)
    split_idx = int(len(rows) * split_ratio)
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]

    # Save train.csv
    with open(train_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["wav", "rir", "clean"])
        writer.writerows(train_rows)

    # Save val.csv
    with open(val_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["wav", "rir", "clean"])
        writer.writerows(val_rows)

    print(f"✅ Train/Val CSV created")
    print(f"   Train: {train_path}, {len(train_rows)} samples")
    print(f"   Val:   {val_path}, {len(val_rows)} samples")

if __name__ == "__main__":
    rows = collect_samples()
    split_and_save(rows, OUTPUT_TRAIN, OUTPUT_VAL, split_ratio=0.8)
