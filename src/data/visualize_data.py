#!/usr/bin/env python3
"""
Visualizza i dati di tracking con i bounding box sovrapposti.
"""
import argparse
import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import random
import configparser

DATA_ROOT = "data/raw/tracking-2023/train/train"

# Se la classe nel GT è -1, useremo i colori basati sull'ID per distinguere gli oggetti
def get_color(id_val):
    random.seed(id_val)
    return (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

def read_seqinfo(seq_path):
    """Legge il file seqinfo.ini per capire estensione e lunghezza."""
    ini_path = os.path.join(seq_path, "seqinfo.ini")
    info = {
        "imDir": "img1",
        "imExt": ".jpg",
        "seqLength": 100
    }
    
    if os.path.exists(ini_path):
        config = configparser.ConfigParser()
        try:
            config.read(ini_path)
            if 'Sequence' in config:
                seq = config['Sequence']
                info["imDir"] = seq.get('imDir', 'img1')
                info["imExt"] = seq.get('imExt', '.jpg')
                info["seqLength"] = int(seq.get('seqLength', 0))
        except Exception as e:
            print(f"Errore lettura seqinfo.ini: {e}")
            
    return info

def draw_boxes_on_frame(frame, frame_idx, df_gt):
    """Disegna i box sul frame corrente."""
    if df_gt is None or df_gt.empty:
        return frame
        
    # Filtra per frame corrente
    current_gt = df_gt[df_gt['frame'] == frame_idx]
    
    for _, row in current_gt.iterrows():
        # Parsing coordinate (MOT format)
        x, y, w, h = int(row['bb_left']), int(row['bb_top']), int(row['bb_width']), int(row['bb_height'])
        obj_id = int(row['id'])
        
        # Ottieni colore random per ID, per la classe tocca capire 
        color = get_color(obj_id)
        
        # Disegna rettangolo
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        
        # Label (ID)
        label = f"ID:{obj_id}"
        cv2.putText(frame, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return frame

def visualize_sequence(split, seq_name=None, num_frames=4, data_root=DATA_ROOT):
    # 1. Costruisci il percorso corretto (zip/non-zip)
    if split == "train" and "train/train" not in data_root and os.path.exists(os.path.join(data_root, "train/train")):
         split_dir = os.path.join(data_root, "train/train")
    else:
         split_dir = os.path.join(data_root) # Assumiamo che data_root punti già alla cartella contenente le sequenze (es. .../train/train)

    if not os.path.exists(split_dir):
        print(f"Errore path: {split_dir} non trovato.")
        print(f"Suggerimento: Controlla che DATA_ROOT in cima allo script corrisponda alla tua cartella.")
        return

    # 2. Selezione Sequenza
    if seq_name is None:
        candidates = [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
        if not candidates:
            print("Nessuna cartella trovata in", split_dir)
            return
        seq_name = random.choice(candidates)
        print(f"Sequenza casuale: {seq_name}")
    
    seq_path = os.path.join(split_dir, seq_name)
    print(f"Caricamento: {seq_path}")

    # 3. Lettura Info Sequenza
    seq_info = read_seqinfo(seq_path)
    img_dir = os.path.join(seq_path, seq_info["imDir"])
    
    if not os.path.exists(img_dir):
        print(f"Errore: Cartella immagini {img_dir} non trovata.")
        return

    # 4. Caricamento GT
    gt_path = os.path.join(seq_path, "gt", "gt.txt")
    df_gt = None
    if os.path.exists(gt_path):
        print("GT trovato.")
        # Definiamo 10 colonne perché il tuo file ne ha 10 (l'ultima è filler solitamente)
        cols = ["frame", "id", "bb_left", "bb_top", "bb_width", "bb_height", "conf", "class", "vis", "unused"]
        try:
            df_gt = pd.read_csv(gt_path, header=None, names=cols)
        except:
            # Fallback se le colonne sono meno
            df_gt = pd.read_csv(gt_path, header=None)
            df_gt.columns = cols[:len(df_gt.columns)]
    
    # 5. Selezione Frame da visualizzare
    total_frames = seq_info["seqLength"]
    if total_frames == 0:
        # Fallback: conta i file se seqinfo fallisce
        total_frames = len([name for name in os.listdir(img_dir) if name.endswith(seq_info["imExt"])])
    
    print(f"🎞️ Totale frames: {total_frames}")
    
    step = max(1, total_frames // num_frames)
    indices = [i * step + 1 for i in range(num_frames)] # +1 perché i file partono da 1 solitamente

    # 6. Loop Visualizzazione
    processed_images = []
    
    for frame_idx in indices:
        # Costruisci nome file: es. 000001.jpg (formato standard 6 cifre)
        # Se i tuoi file sono 1.jpg invece di 000001.jpg, cambia {:06d} in {}
        fname = f"{frame_idx:06d}{seq_info['imExt']}"
        fpath = os.path.join(img_dir, fname)
        
        if not os.path.exists(fpath):
            # Prova fallback senza zeri iniziali
            fname_alt = f"{frame_idx}{seq_info['imExt']}"
            fpath = os.path.join(img_dir, fname_alt)
        
        if os.path.exists(fpath):
            img = cv2.imread(fpath)
            if img is None: continue
            
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            if df_gt is not None:
                img = draw_boxes_on_frame(img, frame_idx, df_gt)
                
            processed_images.append((img, frame_idx))
        else:
            print(f"Manca file: {fname}")

    # 7. Plot
    if processed_images:
        rows = 1
        cols = len(processed_images)
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5))
        if cols == 1: axes = [axes]
        
        for ax, (img, idx) in zip(axes, processed_images):
            ax.imshow(img)
            ax.set_title(f"Frame {idx}")
            ax.axis('off')
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="train", help="Non usato molto ora, definisce root")
    parser.add_argument("--seq", type=str, default=None)
    parser.add_argument("--frames", type=int, default=3)
    
    args = parser.parse_args()
    visualize_sequence(args.split, args.seq, args.frames)