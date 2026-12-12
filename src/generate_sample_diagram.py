"""Script untuk membuat citra diagram edukasi sintetis sebagai sampel uji awal."""

import os
from PIL import Image, ImageDraw, ImageFont

def create_geometry_sample(output_path: str):
    """Membuat diagram segitiga geometri matematika dengan sudut dan panjang sisi."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    img = Image.new("RGB", (800, 600), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    # Gambar Segitiga Siku-siku ABC
    pt_a = (200, 480) # Sudut siku-siku
    pt_b = (600, 480) # Alas
    pt_c = (200, 150) # Puncak
    
    # Garis segitiga
    draw.polygon([pt_a, pt_b, pt_c], outline=(0, 51, 102), width=4)
    
    # Kotak siku-siku di A
    draw.rectangle([pt_a[0], pt_a[1]-30, pt_a[0]+30, pt_a[1]], outline=(204, 0, 0), width=3)
    
    # Label Titik
    draw.text((160, 480), "A", fill=(0, 0, 0))
    draw.text((620, 480), "B", fill=(0, 0, 0))
    draw.text((180, 110), "C", fill=(0, 0, 0))
    
    # Keterangan Ukuran
    draw.text((380, 500), "Alas (AB) = 12 cm", fill=(0, 51, 102))
    draw.text((60, 300), "Tinggi (AC) = 9 cm", fill=(0, 51, 102))
    draw.text((430, 280), "Sisi Miring (BC) = ?", fill=(153, 0, 0))
    
    # Judul Diagram
    draw.text((250, 40), "DIAGRAM MATEMATIKA: SEGITIGA SIKU-SIKU ABC", fill=(0, 0, 0))
    
    img.save(output_path)
    print(f"[Sample Generator] Berhasil membuat diagram sampel di: {output_path}")

def create_photosynthesis_sample(output_path: str):
    """Membuat bagan sains sederhana proses fotosintesis tumbuhan."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    img = Image.new("RGB", (800, 600), color=(245, 250, 245))
    draw = ImageDraw.Draw(img)
    
    # Judul
    draw.text((230, 30), "BAGAN PROSES FOTOSINTESIS PADA TUMBUHAN HIJAU", fill=(0, 102, 0))
    
    # Matahari (Input Energi Cahaya)
    draw.ellipse([80, 80, 200, 200], fill=(255, 204, 0), outline=(204, 153, 0), width=3)
    draw.text((95, 135), "Cahaya Matahari\n(Energi Foton)", fill=(102, 51, 0))
    
    # Daun / Kloroplas (Pusat Reaksi)
    draw.ellipse([260, 180, 560, 400], fill=(102, 204, 102), outline=(0, 102, 0), width=4)
    draw.text((330, 270), "DAUN (KLOROPIL)\nReaksi Terang & Reaksi Gelap", fill=(255, 255, 255))
    
    # Masukan (Input)
    # CO2 dari Udara
    draw.rectangle([100, 280, 220, 340], fill=(204, 229, 255), outline=(0, 102, 204), width=2)
    draw.text((115, 300), "Gas CO2\n(Karbon Dioksida)", fill=(0, 51, 153))
    
    # H2O dari Akar
    draw.rectangle([340, 460, 480, 520], fill=(204, 255, 255), outline=(0, 153, 153), width=2)
    draw.text((355, 480), "Air (H2O)\n(Diserap dari Akar)", fill=(0, 102, 102))
    
    # Keluaran (Output)
    # Gas Oksigen
    draw.rectangle([600, 210, 720, 270], fill=(255, 255, 204), outline=(204, 153, 0), width=2)
    draw.text((615, 230), "Gas O2\n(Oksigen ke Udara)", fill=(153, 102, 0))
    
    # Glukosa / Makanan
    draw.rectangle([600, 330, 740, 390], fill=(255, 204, 204), outline=(204, 0, 0), width=2)
    draw.text((615, 350), "Glukosa (C6H12O6)\n(Energi / Makanan)", fill=(153, 0, 0))
    
    img.save(output_path)
    print(f"[Sample Generator] Berhasil membuat diagram sains di: {output_path}")

if __name__ == "__main__":
    create_geometry_sample("data/sample_test/geometri_segitiga.png")
    create_photosynthesis_sample("data/sample_test/sains_fotosintesis.png")
