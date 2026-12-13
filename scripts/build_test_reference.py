"""Construct and verify the 160-pair hold-out Kurikulum Merdeka BSE reference dataset (32 images x 5 Bloom levels)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cognitive_control.lexical_verifier import LexicalVerifier

# Each entry corresponds strictly to visual labels, equations, or official BSE textbook prose for that locked image.
ITEMS: dict[str, dict[str, tuple[str, str]]] = {
    "BIO_01": {
        "C1": ("Sebutkan nama organel sel tumbuhan pada diagram yang berfungsi menyimpan getah sel serta organel tempat berlangsungnya fotosintesis!", "Vakuola (berisi getah sel) dan kloroplas."),
        "C2": ("Jelaskan fungsi plasmodesmata dan badan golgi yang ditunjukkan pada diagram ultrastruktur sel tumbuhan tersebut!", "Plasmodesmata berfungsi menghubungkan sitoplasma antarsel melalui dinding sel, sedangkan badan golgi memodifikasi dan mengemas zat dalam vesikel."),
        "C3": ("Tentukan jenis sel tersebut (prokariot atau eukariot) serta kelompok makhluk hidupnya berdasarkan organel yang berlabel pada gambar!", "Sel eukariot tumbuhan karena memiliki membran nukleus sejati, dinding sel, vakuola besar, dan kloroplas."),
        "C4": ("Bandingkan peran dinding sel dan membran plasma, lalu analisislah apa dampak pada sel tumbuhan jika vakuola kehilangan banyak air secara drastis!", "Dinding sel memberi kekakuan struktural dan membran plasma mengatur transportasi zat; jika vakuola menyusut drastis, tekanan turgor turun dan terjadi plasmolisis sehingga sel menjadi layu."),
        "C5": ("Evaluasilah pernyataan bahwa diagram sel tersebut merupakan sel hewan karena memiliki nukleus dan mitokondria!", "Pernyataan tidak tepat; walaupun sel hewan juga memiliki nukleus dan mitokondria, gambar jelas memiliki dinding sel berlamela tengah, plasmodesmata, vakuola sentral besar, dan kloroplas yang khas dimiliki sel tumbuhan."),
    },
    "BIO_02": {
        "C1": ("Sebutkan empat ruang utama jantung beserta pembuluh darah besar berlabel yang keluar dari ventrikel/bilik kiri dan bilik kanan pada gambar!", "Atrium/serambi kanan, ventrikel/bilik kanan, atrium/serambi kiri, dan ventrikel/bilik kiri; aorta keluar dari bilik kiri dan arteri paru dari bilik kanan."),
        "C2": ("Jelaskan bagaimana cara jantung mengalirkan darah antarrongga serta peran katup jantung yang tampak pada irisan tersebut!", "Darah masuk melalui serambi lalu dipompa ke bilik untuk diteruskan ke paru-paru atau seluruh tubuh, sementara katup memastikan aliran darah tetap searah dan tidak berbalik."),
        "C3": ("Tentukan kondisi kandungan oksigen darah yang mengalir masuk melalui vena paru ke serambi kiri dan melalui vena cava ke serambi kanan sesuai kode warna pada diagram!", "Vena paru membawa darah kaya oksigen (berwarna merah) ke serambi kiri, sedangkan vena cava membawa darah miskin oksigen (berwarna biru) ke serambi kanan."),
        "C4": ("Analisislah mengapa dinding otot ventrikel/bilik kiri pada penampang jantung tampak jauh lebih tebal dibandingkan dinding ventrikel/bilik kanan!", "Karena bilik kiri harus menghasilkan tekanan pompa lebih besar untuk mengedarkan darah ke seluruh tubuh melalui aorta, sedangkan bilik kanan hanya memompa darah ke paru-paru yang dekat."),
        "C5": ("Evaluasilah dampak fungsional yang terjadi apabila katup antara serambi kiri dan bilik kiri mengalami kebocoran saat bilik berkontraksi!", "Sebagian darah akan mengalir balik ke serambi kiri sehingga volume darah bersih yang masuk ke aorta menurun dan membebani kerja jantung serta sirkulasi paru."),
    },
    "BIO_03": {
        "C1": ("Sebutkan tujuh bagian penyusun sistem pernapasan manusia yang diberi label mulai dari hidung hingga diafragma pada gambar!", "Hidung, faring, laring, trakea, bronkus, paru-paru, dan diafragma."),
        "C2": ("Jelaskan urutan perjalanan udara dari hidung sampai paru-paru serta fungsi diafragma berdasarkan diagram tersebut!", "Udara masuk lewat hidung menuju faring, laring, trakea, lalu bercabang di bronkus masuk ke paru-paru; gerakan naik-turun diafragma mengubah volume rongga dada saat bernapas."),
        "C3": ("Tentukan bagian berlabel pada gambar yang menjadi jalur percabangan udara tepat sebelum memasuki paru-paru kiri dan kanan!", "Bronkus."),
        "C4": ("Analisislah bagaimana pengaruh kelumpuhan otot diafragma terhadap perubahan volume rongga dada dan mekanisme menghirup udara!", "Jika diafragma gagal berkontraksi mendatar ke bawah, pembesaran volume rongga dada tidak optimal sehingga tekanan udara di paru-paru sulit turun di bawah tekanan luar dan udara sukar masuk."),
        "C5": ("Evaluasilah argumen bahwa penyumbatan total pada trakea jauh lebih kritis dibandingkan penyumbatan pada salah satu bronkus!", "Argumen tersebut tepat karena trakea merupakan saluran tunggal utama yang menyuplai kedua paru-paru sekaligus, sedangkan penyumbatan satu bronkus masih menyisakan ventilasi pada paru-paru sisi lainnya."),
    },
    "BIO_04": {
        "C1": ("Sebutkan lima kelompok makhluk hidup penghuni tanah yang berinteraksi dalam jaring-jaring makanan pada gambar!", "Jamur, cacing tanah, isopoda, serangga ekor pegas, bakteri, protista, cacing nematoda, serta tungau pemakan cendawan atau tungau predator."),
        "C2": ("Jelaskan peran daun kering serta organisme pengurai seperti bakteri dan jamur terhadap ketersediaan nutrisi bagi akar tumbuhan pada ekosistem tanah tersebut!", "Daun kering merupakan bahan organik mati yang diuraikan bakteri dan jamur menjadi unsur hara mineral sehingga dapat diserap kembali oleh akar tumbuhan."),
        "C3": ("Tentukan komponen awal penyedia energi organik serta satu contoh predator puncak pada jaring-jaring makanan ekosistem tanah di gambar!", "Penyedia energi organik awal berasal dari tumbuhan (akar tumbuhan dan daun kering), sedangkan contoh predator tingkat atasnya adalah tungau predator."),
        "C4": ("Analisislah apa dampak berantai pada komunitas tanah di gambar apabila populasi tungau predator mengalami penurunan drastis akibat paparan insektisida!", "Populasi mangsa langsung seperti cacing nematoda, serangga ekor pegas, dan tungau pemakan cendawan dapat meningkat tajam karena kehilangan pemangsa alaminya, sehingga menekan komunitas cendawan dan mikroba."),
        "C5": ("Evaluasilah pernyataan bahwa pohon di permukaan tetap dapat tumbuh subur meskipun seluruh mikoriza, bakteri, dan cacing tanah di lapisan bawah gambar dihilangkan!", "Pernyataan tersebut keliru karena tanpa pengurai dan mikoriza, daur ulang bahan organik daun kering menjadi hara terhenti dan penyerapan unsur hara serta aerasi tanah bagi akar menurun drastis."),
    },
    "BIO_05": {
        "C1": ("Sebutkan komponen genetik yang ditunjukkan berurutan dari tingkat sel hingga molekul heliks ganda pada gambar!", "Sel, nukleus, kromosom (terdiri dari 2 kromatid), dan untai DNA."),
        "C2": ("Jelaskan keterkaitan struktural antara nukleus, kromosom, kromatid, dan DNA sebagaimana diilustrasikan pada gambar!", "Nukleus di dalam sel berisi kromosom yang terdiri atas dua kromatid kembar, dan setiap kromosom terbentuk dari lilitan padat benang DNA heliks ganda pembawa gen."),
        "C3": ("Tentukan jumlah kromatid yang menyusun satu unit kromosom berstruktur huruf X serta lokasi pembungkusnya pada gambar!", "Satu kromosom metafase tersebut tersusun dari 2 kromatid dan berada di dalam nukleus sel."),
        "C4": ("Analisislah apa yang akan terjadi jika terjadi kegagalan pemisahan kromosom saat pembelahan sel sehingga individu memiliki kelebihan atau kekurangan jumlah kromosom (seperti XXY atau X0)!", "Kegagalan pemisahan (nondisjungsi) mengubah jumlah kromosom pada sel anakan, menimbulkan kelainan genetik aneuploidi seperti sindrom Klinefelter (XXY) atau sindrom Turner (X0)."),
        "C5": ("Evaluasilah kesesuaian klaim bahwa setiap segmen sepanjang untai DNA pada gambar berfungsi langsung sebagai gen pengode protein!", "Klaim tersebut tidak akurat karena hanya potongan/lokus tertentu pada DNA yang berupa gen aktif pengode protein, sementara sebagian besar urutan lainnya merupakan daerah non-pengode."),
    },
    "BIO_06": {
        "C1": ("Sebutkan empat tahapan utama respirasi aerob dan organel bermembran ganda tempat berlangsungnya tahap oksidasi piruvat hingga fosforilasi oksidatif!", "Glikolisis, oksidasi asam piruvat, siklus asam sitrat, dan fosforilasi oksidatif; organel yang berperan adalah mitokondria."),
        "C2": ("Jelaskan peran molekul NADH yang ditunjukkan panah pada bagan dalam menghubungkan tahap awal menuju fosforilasi oksidatif!", "NADH berfungsi membawa elektron berenergi tinggi hasil glikolisis, oksidasi asam piruvat, dan siklus asam sitrat ke sistem transpor elektron pada fosforilasi oksidatif untuk sintesis ATP."),
        "C3": ("Tentukan senyawa substrat awal dan hasil produk pada tahap glikolisis serta produk langsung oksidasi asam piruvat sesuai label gambar!", "Glukosa diubah menjadi asam piruvat pada glikolisis (disertai ATP), kemudian asam piruvat diubah menjadi asetil KoA."),
        "C4": ("Analisislah mengapa glikolisis pada diagram digambarkan di luar organel mitokondria serta apa akibat pada siklus asam sitrat jika transpor elektron berhenti karena tidak ada oksigen!", "Glikolisis berlangsung di sitosol tanpa membutuhkan oksigen; bila fosforilasi oksidatif terhenti, NADH menumpuk dan gagal teroksidasi kembali menjadi NAD+ sehingga oksidasi piruvat dan siklus asam sitrat ikut berhenti."),
        "C5": ("Evaluasilah pernyataan bahwa siklus asam sitrat menghasilkan jauh lebih banyak ATP secara langsung dibandingkan tahap fosforilasi oksidatif!", "Pernyataan salah karena sebagian besar energi (ATP) respirasi aerob dihasilkan secara kemiosmotik pada tahap fosforilasi oksidatif melalui transpor elektron, bukan secara langsung di siklus asam sitrat."),
    },
    "BIO_07": {
        "C1": ("Sebutkan tiga kelompok mekanisme fotosintesis beserta masing-masing contoh tanamannya yang ditampilkan pada gambar!", "Fotosintesis C3 (padi), fotosintesis C4 (jagung), dan fotosintesis CAM (nanas)."),
        "C2": ("Jelaskan perbedaan tempat terjadinya siklus Calvin dan jalur penambatan CO2 awal antara tanaman C4 (jagung) dan C3 (padi) pada bagan!", "Pada tanaman C3 fiksasi CO2 dan siklus Calvin langsung terjadi di sel yang sama, sedangkan pada tanaman C4 CO2 terlebih dahulu difiksasi PEP menjadi asam malat di sel mesofil lalu dilepas ke siklus Calvin di sel seludang pembuluh."),
        "C3": ("Tentukan senyawa antara yang terbentuk setelah CO2 masuk pada malam hari di daun nanas (CAM) serta waktu berjalannya siklus Calvin pada bagan tersebut!", "CO2 diubah menjadi HCO3- lalu asam malat pada malam hari dan disimpan di vakuola, sedangkan siklus Calvin membentuk glukosa berlangsung pada siang hari."),
        "C4": ("Bandingkan waktu pembukaan stomata antara tanaman CAM dan C3 pada diagram, lalu analisislah mengapa mekanisme CAM menguntungkan tanaman seperti nanas di lingkungan kering!", "Stomata tanaman CAM membuka pada malam hari yang sejuk dan lembap sehingga meminimalkan kehilangan air melalui transpirasi pada siang hari terik, tetap menyediakan CO2 dari asam malat bagi siklus Calvin."),
        "C5": ("Evaluasilah tanaman manakah antara padi (C3) dan jagung (C4) yang lebih efisien berfotosintesis pada suhu lingkungan tinggi dan cahaya terik berdasarkan struktur pemisahan sel pada diagram!", "Jagung (C4) lebih efisien karena memiliki pemisahan sel mesofil dan sel seludang pembuluh yang memekatkan CO2 di sekitar RuBisCO sehingga menekan fotorespirasi pada suhu tinggi."),
    },
    "BIO_08": {
        "C1": ("Sebutkan lima jenis sel terdiferensiasi yang dapat dihasilkan dari sel puncak embrionik pada bagan kloning terapeutik!", "Sel darah induk, sel pankreas, sel otot jantung, sel ginjal, sel hati, dan sel syaraf."),
        "C2": ("Jelaskan urutan proses kloning terapeutik mulai dari biopsi sel somatik pasien hingga tahap transplantasi menurut bagan!", "Inti sel somatik dari biopsi pasien ditransfer ke dalam oosit tanpa inti (transfer inti), berkembang menjadi sel puncak embrionik yang dikultur, lalu diarahkan menjadi sel khusus untuk ditransplantasikan kembali ke pasien."),
        "C3": ("Tentukan asal materi genetik inti sel yang digunakan pada tahap transfer inti serta jenis sel yang dibiakkan dalam cawan kultur!", "Materi genetik inti berasal dari sel somatik pasien yang digabungkan dengan sitoplasma oosit untuk menghasilkan sel puncak embrionik di cawan kultur."),
        "C4": ("Analisislah keuntungan imunologis penggunaan sel otot jantung atau sel pankreas hasil kloning terapeutik tersebut dibandingkan donor jaringan dari orang lain!", "Karena inti sel hasil diferensiasi identik secara genetik dengan DNA pasien, jaringan hasil transplantasi meminimalkan risiko penolakan oleh sistem imun tubuh pasien."),
        "C5": ("Evaluasilah perbedaan tujuan medis serta pertimbangan etis kloning terapeutik pada gambar dibandingkan kloning reproduktif untuk menciptakan individu baru!", "Kloning terapeutik bertujuan memproduksi sel atau jaringan pengganti bagi pengobatan pasien tanpa melahirkan individu baru, namun tetap memerlukan kajian etika terkait pemanfaatan oosit dan sel puncak embrionik."),
    },
    "FIS_01": {
        "C1": ("Sebutkan seluruh besaran dan komponen berlabel pada skema rangkaian hambatan listrik seri tersebut!", "Sumber tegangan V, resistor R1 dan R2, arus I1 dan I2, serta beda potensial jepit V1 dan V2."),
        "C2": ("Jelaskan hubungan antara kuat arus I1 dan I2 serta hubungan tegangan total V dengan V1 dan V2 pada rangkaian seri seperti gambar!", "Karena hanya memiliki satu lintasan tertutup tanpa percabangan, arus I1 sama dengan I2 (I1 = I2), sedangkan tegangan sumber total terbagi sebagai V = V1 + V2."),
        "C3": ("Jika tegangan sumber V = 12 V, hambatan R1 = 4 ohm, dan R2 = 2 ohm seperti konfigurasi seri pada gambar, hitunglah nilai arus total serta tegangan V1 dan V2!", "Hambatan total R_total = 6 ohm, sehingga arus I1 = I2 = 12/6 = 2 A; V1 = 2 × 4 = 8 V dan V2 = 2 × 2 = 4 V."),
        "C4": ("Analisislah apa dampak yang terjadi pada arus I1, I2, dan tegangan pada R2 apabila hambatan R1 putus menjadi rangkaian terbuka!", "Lintasan seri terputus sehingga arus I1 dan I2 menjadi nol (0 A) di seluruh rangkaian dan tidak ada beda potensial pada R2 (V2 = 0 V)."),
        "C5": ("Evaluasilah pernyataan seorang siswa bahwa karena arus melewati R1 lebih dahulu, nilai I1 selalu lebih besar daripada I2 pada rangkaian gambar tersebut!", "Pernyataan tersebut keliru sesuai hukum kekekalan muatan/Hukum I Kirchhoff pada lintasan seri tanpa percabangan: muatan tidak hilang di resistor sehingga I1 selalu sama dengan I2."),
    },
    "FIS_02": {
        "C1": ("Sebutkan komponen dan nilai sumber tegangan listrik yang terlihat pada masing-masing cabang rangkaian majemuk di gambar!", "Satu simbol resistor di cabang atas, sumber tegangan 9 V di cabang tengah, dan sumber tegangan 12 V di cabang bawah."),
        "C2": ("Jelaskan aturan Hukum II Kirchhoff mengenai penjumlahan aljabar GGL dan penurunan potensial dalam setiap loop tertutup pada rangkaian dua loop seperti gambar!", "Pada setiap lintasan tertutup (loop), jumlah aljabar gaya gerak listrik sumber dan penurunan tegangan I·R sama dengan nol (ΣE + ΣIR = 0)."),
        "C3": ("Tentukan besar kuat arus yang mengalir pada resistor cabang atas bila hambatan resistor R = 10 ohm dan kutub positif baterai 9 V serta 12 V terpasang searah kiri dalam konfigurasi paralel terhadap cabang baterai tanpa hambatan dalam ideal! Namun bila baterai memiliki hambatan dalam r1 = 0,5 ohm (9 V) dan r2 = 0,5 ohm (12 V) dengan R = 100 ohm, hitunglah besar arus yang melewati R sesuai soal rangkaian majemuk!", "Menggunakan Hukum Kirchhoff dengan r1=r2=0,5 Ω dan R=100 Ω: tegangan node ≈ 10,49 V dan arus pada R ≈ 0,105 A."),
        "C4": ("Analisislah perubahan besar arus total yang melewati resistor bagian atas jika sumber tegangan cabang tengah (9 V) dilepas sehingga hanya menyisakan sumber 12 V dengan hambatan dalam r = 0,5 Ω terhubung seri dengan resistor 100 Ω!", "Dengan hanya satu sumber 12 V, hambatan total menjadi 100,5 Ω sehingga arus berubah menjadi I = 12 / 100,5 ≈ 0,119 A (naik dibanding saat dipengaruhi cabang baterai 9 V yang bertegangan lebih rendah)."),
        "C5": ("Evaluasilah bahaya atau anomali arus sirkulasi jika dua sumber tegangan berbeda nilai (9 V dan 12 V) dirangkai paralel langsung tanpa hambatan dalam berarti seperti pada dua cabang bawah gambar!", "Jika hambatan dalam sangat kecil, selisih tegangan ΔV = 3 V akan memicu arus sirkulasi besar dari baterai 12 V mengisi/memanaskan baterai 9 V secara berbahaya."),
    },
    "FIS_03": {
        "C1": ("Sebutkan jenis alat ukur listrik beserta jumlah lampu pijar yang tergambar pada skema rangkaian tersebut!", "Satu buah amperemeter (A), satu buah voltmeter (V), tiga buah lampu, dan satu sumber baterai."),
        "C2": ("Jelaskan alasan pemasangan amperemeter (A) secara seri dengan cabang utama dan voltmeter (V) secara paralel pada cabang dua lampu di gambar!", "Amperemeter dipasang seri agar seluruh arus cabang utama melewatinya, sedangkan voltmeter dipasang paralel agar mengukur beda potensial antar kedua ujung cabang paralel lampu."),
        "C3": ("Jika ketiga lampu identik berhambatan masing-masing R = 6 ohm dan baterai bertegangan 9 V, hitunglah hambatan total rangkaian dan arus yang terbaca di amperemeter (A)!", "Dua lampu paralel memiliki R_p = 3 ohm, diserikan lampu utama sehingga R_total = 6 + 3 = 9 ohm; arus terbaca A = 9 V / 9 Ω = 1 A."),
        "C4": ("Analisislah apa yang terjadi pada nyala kedua lampu yang tersusun paralel serta pembacaan amperemeter (A) apabila lampu tunggal di sebelah kiri putus!", "Karena lampu di sebelah kiri berada pada cabang utama seri dengan baterai, putusnya lampu tersebut memutus seluruh arus rangkaian sehingga pembacaan A menjadi 0 dan kedua lampu paralel ikut padam."),
        "C5": ("Evaluasilah apakah penempatan alat ukur amperemeter (A) dan voltmeter (V) pada diagram sudah tepat sesuai kaidah pengukuran besaran listrik!", "Sudah tepat secara prinsip pengukuran karena A tersambung seri di lintasan utama untuk mengukur arus total dan V terpasang paralel melintasi cabang lampu untuk mengukur tegangan cabang."),
    },
    "FIS_04": {
        "C1": ("Sebutkan enam bagian utama motor listrik arus searah yang diberi label pada gambar!", "Kutub Utara (U), Kutub Selatan (S), kumparan/stator (rotor loop), komutator, sikat (brush), dan sumber baterai (+ / -)."),
        "C2": ("Jelaskan arah medan magnet B serta peran komutator belah dan sikat dalam mempertahankan putaran motor secara berkelanjutan!", "Medan magnet B mengarah dari Kutub Utara (U) menuju Kutub Selatan (S); sikat menyalurkan arus ke komutator belah yang membalik arah arus di kumparan setiap setengah putaran agar torsi tetap searah."),
        "C3": ("Tentukan arah gaya magnetik (F) yang bekerja pada masing-masing sisi kumparan kiri dan kanan sesuai tanda panah label gaya berlawanan arah pada gambar!", "Kedua sisi kawat sejajar mengalami gaya Lorentz F berlawanan arah (satu sisi ke bawah dan sisi lainnya ke atas) membentuk momen kopel putar."),
        "C4": ("Analisislah dampak terhadap arah dan kelajuan putaran kumparan apabila kutub baterai pada bagian bawah ditukar polaritasnya serta kuat arus listrik diperbesar dua kali lipat!", "Pembalikan polaritas baterai membalik arah arus dan membalik arah putaran motor, sedangkan pembesaran arus dua kali lipat memperbesar gaya Lorentz F dan torsi putar."),
        "C5": ("Evaluasilah apa yang terjadi pada putaran kumparan jika komutator berbentuk cincin belah pada diagram diganti dengan cincin utuh tanpa pembalikan arus!", "Tanpa cincin belah (komutator), arus tidak berbalik setiap setengah putaran sehingga setelah melewati posisi vertikal gaya magnet justru menarik kumparan berbalik dan motor gagal berputar penuh terus-menerus."),
    },
    "FIS_05": {
        "C1": ("Sebutkan simbol vektor gaya resultan, kedua komponen penyusunnya, serta sudut acuan yang tampak pada koordinat Kartesius gambar!", "Vektor resultan F, komponen horizontal Fx pada sumbu x, komponen vertikal Fy pada sumbu y, serta sudut θ terhadap sumbu x positif."),
        "C2": ("Jelaskan arti garis putus-putus proyeksi dari ujung vektor F menuju sumbu x dan sumbu y pada diagram vektor tersebut!", "Garis proyeksi tegak lurus menunjukkan penguraian satu vektor gaya F menjadi dua komponen saling tegak lurus yakni Fx di arah mendatar dan Fy di arah vertikal."),
        "C3": ("Dengan menghitung jumlah petak grid pada diagram (tiap 1 kotak = 1 N, ujung vektor F berada di 5 petak mendatar dan 4 petak vertikal), hitunglah besar komponen Fx, Fy, dan magnitudo resultan F!", "Dari petak gambar Fx = 5 N dan Fy = 4 N, sehingga besar F = √(5² + 4²) = √41 ≈ 6,4 N."),
        "C4": ("Analisislah bagaimana perubahan nilai besar komponen Fx dan Fy apabila sudut θ diperbesar mendekati 90° sementara panjang/besar vektor F dipertahankan tetap!", "Ketika θ mendekati 90°, nilai cos θ mengecil dan sin θ membesar sehingga komponen Fx menyusut menuju nol dan komponen Fy membesar mendekati F."),
        "C5": ("Evaluasilah pernyataan bahwa komponen vertikal Fy selalu bernilai lebih besar daripada komponen horizontal Fx untuk setiap sudut θ lancip!", "Pernyataan keliru karena Fy = F sin θ hanya lebih besar dari Fx = F cos θ saat sudut θ > 45°; pada sudut θ < 45° nilai Fx lebih besar dari Fy."),
    },
    "FIS_06": {
        "C1": ("Sebutkan persamaan penguraian komponen vektor gaya ke arah sumbu x dan sumbu y yang tertulis pada diagram!", "Fx = F cos θ dan Fy = F sin θ."),
        "C2": ("Jelaskan mengapa fungsi kosinus digunakan untuk komponen sumbu x dan sinus untuk komponen sumbu y berdasarkan posisi sudut θ pada segitiga proyeksi di gambar!", "Sudut θ diapit oleh vektor miring F dan sisi samping (sumbu x), sehingga cos θ = Fx/F menghasilkan Fx = F cos θ, sedangkan sisi depan sejajar sumbu y memberi Fy = F sin θ."),
        "C3": ("Menggunakan rumus penguraian vektor pada gambar, jika vektor F bernilai 300 km dengan sudut θ = 30° terhadap sumbu x (timur ke utara), hitunglah besar komponen mendatar Fx dan komponen vertikal Fy!", "Fx = 300 cos 30° = 150√3 ≈ 259,8 km ke timur, dan Fy = 300 sin 30° = 150 km ke utara."),
        "C4": ("Analisislah perubahan rumus penguraian pada sumbu x dan sumbu y jika sudut acuan θ pada diagram dipindahkan menjadi diukur dari sumbu vertikal y (bukan sumbu x)!", "Jika sudut θ diukur dari sumbu y, sisi samping sudut menjadi sumbu y sehingga persamaan bertukar menjadi Fy = F cos θ dan Fx = F sin θ."),
        "C5": ("Evaluasilah kebenaran matematis penggabungan kembali komponen pada diagram melalui persamaan √(Fx² + Fy²) = F!", "Benar karena Fx = F cos θ dan Fy = F sin θ memenuhi √(F² cos²θ + F² sin²θ) = F√(cos²θ + sin²θ) = F sesuai identitas trigonometri dan teorema Pythagoras."),
    },
    "FIS_07": {
        "C1": ("Sebutkan jenis dua lensa beserta label komponen optik utama yang terdapat pada diagram prinsip kerja teleskop!", "Sinar datang sejajar, lensa objektif (lensa cembung), dan lensa okuler (lensa cembung)."),
        "C2": ("Jelaskan jalur pembiasan berkas sinar datang dari objek jauh mulai dari lensa objektif hingga melewati lensa okuler seperti ditunjukkan gambar!", "Sinar datang sejajar dibiaskan oleh lensa cembung objektif hingga mengumpul membentuk bayangan nyata terbalik di titik fokusnya, lalu diteruskan menuju lensa okuler untuk diperbesar ke mata pengamat."),
        "C3": ("Jika panjang fokus lensa objektif (f_ob) sebuah teleskop seperti pada gambar adalah 80 cm dan lensa okuler (f_ok) adalah 4 cm untuk mata tak berakomodasi, hitunglah perbesaran sudut teleskop dan panjang tubusnya!", "Perbesaran sudut M = f_ob / f_ok = 80 / 4 = 20 kali, dan panjang teleskop d = f_ob + f_ok = 84 cm."),
        "C4": ("Analisislah mengapa diameter lensa objektif pada gambar dibuat jauh lebih besar daripada lensa okuler serta pengaruhnya terhadap keterlihatan benda langit redup!", "Diameter lensa objektif besar berfungsi mengumpulkan cahaya lebih banyak dari objek jauh agar bayangan yang dibentuk cukup terang dan beresolusi tinggi sebelum diamati okuler."),
        "C5": ("Evaluasilah apakah susunan lensa pada diagram masih dapat berfungsi sebagai teleskop apabila posisi lensa objektif yang berfokus panjang ditukar tepat dengan lensa okuler yang berfokus pendek tanpa mengubah panjang fokusnya!", "Tidak efektif sebagai pembesar objek jauh karena perbesaran sudut M = f_ob / f_ok akan menjadi kurang dari 1 (bayangan justru tampak mengecil)."),
    },
    "FIS_08": {
        "C1": ("Sebutkan komponen fisik yang tampak pada skema cara kerja generator listrik AC di gambar!", "Kutub magnet utara (N) dan selatan (S), garis medan magnet, kumparan kawat berputar, dua cincin luncur penuh (slip ring), sikat kontak, dan panah arus induksi keluar."),
        "C2": ("Jelaskan prinsip perubahan energi serta fungsi dua cincin luncur (slip ring) yang tampak pada ujung poros kumparan generator tersebut!", "Energi gerak mekanik pemutar kumparan memotong garis medan magnet N-S untuk menginduksikan GGL/arus listrik bolak-balik, sementara dua cincin utuh menyalurkan arus keluar ke rangkaian tanpa memutuskan putaran kabel."),
        "C3": ("Tentukan jenis arus listrik (AC bolak-balik atau DC searah) yang dihasilkan konfigurasi dua cincin utuh terpisah pada gambar beserta alasannya!", "Arus bolak-balik (AC) karena masing-masing ujung kumparan tetap tersambung ke cincin penuhnya masing-masing saat sisi kumparan bertukar posisi melewati kutub N dan S tiap setengah putaran."),
        "C4": ("Analisislah dampak pada besar tegangan/arus induksi yang keluar di bagian bawah gambar apabila kumparan diputar lebih cepat dan jumlah lilitannya ditambah!", "Laju perubahan fluks magnetik per satuan waktu semakin besar sehingga gaya gerak listrik (GGL) induksi dan kuat arus keluaran ikut meningkat."),
        "C5": ("Evaluasilah kesalahan klaim yang menyebut diagram generator dua cincin penuh ini sebagai motor arus searah (DC) ber-komutator belah!", "Klaim tersebut keliru karena pada gambar terlihat dua cincin luncur utuh yang terpisah (ciri generator AC), bukan sebuah cincin belah tunggal (komutator DC), dan panah menunjukkan arus listrik keluar."),
    },
    "KIM_01": {
        "C1": ("Sebutkan simbol inti atom, simbol partikel bermuatan negatif yang mengorbit, serta nomor tiga kulit lintasan berlabel pada model atom Bohr tersebut!", "Inti atom bertanda N, partikel elektron (e-), dan tiga lintasan kulit n = 1, n = 2, serta n = 3."),
        "C2": ("Jelaskan arti huruf n = 1, 2, 3 serta panah vektor jarak r dan kecepatan v pada model atom Bohr di gambar!", "Bilangan kuantum utama n menyatakan tingkat energi kulit stasioner elektron dengan jarak jari-jari r dari inti atom N dan kelajuan orbit v."),
        "C3": ("Dengan menghitung jumlah elektron (e-) pada tiap lintasan n = 1, n = 2, dan n = 3 pada gambar serta menerapkan rumus kapasitas maksimum 2n², tentukan jumlah total elektron atom tersebut!", "Kulit n=1 terisi 2 elektron, n=2 terisi 8 elektron, dan n=3 terisi 18 elektron (memenuhi batas 2n² = 2, 8, 18), sehingga total elektronnya 28 (atom Nikel)."),
        "C4": ("Analisislah peristiwa penyerapan atau pelepasan energi menurut teori Bohr apabila sebuah elektron pada lintasan n = 3 berpindah turun ke lintasan n = 1!", "Elektron akan memancarkan/melepaskan foton energi elektromagnetik yang besarnya setara dengan selisih energi tingkat E3 - E1 karena berpindah ke kulit lebih dalam berenergi lebih rendah."),
        "C5": ("Evaluasilah pernyataan bahwa elektron di kulit n = 1 lebih mudah dilepaskan (memerlukan energi ionisasi lebih kecil) dibandingkan elektron di kulit terluar n = 3!", "Pernyataan keliru karena elektron pada kulit n = 1 jaraknya paling dekat ke inti bermuatan positif sehingga mengalami gaya tarik elektrostatik terkuat dan membutuhkan energi ionisasi jauh lebih besar dibanding elektron terluar n = 3."),
    },
    "KIM_02": {
        "C1": ("Sebutkan empat bagian berlabel pada Model Atom Rutherford untuk atom hidrogen tersebut!", "Proton (inti bermuatan +), elektron bermuatan -, lintasan Orbit, dan Ruang kosong."),
        "C2": ("Jelaskan kesimpulan percobaan lempeng emas Rutherford mengenai sebaran massa dan ruang atom sebagaimana diilustrasikan dalam diagram!", "Hampir seluruh massa dan muatan positif (proton) atom terpusat pada inti yang sangat kecil di tengah, sedangkan sebagian besar volume atom hanyalah ruang kosong tempat elektron bergerak di orbitnya."),
        "C3": ("Tentukan muatan listrik total atom hidrogen pada gambar jika terdapat 1 proton di inti dan 1 elektron pada lintasan orbitnya!", "Muatan totalnya netral (0) karena muatan positif (+1) dari satu proton diimbangi oleh muatan negatif (-1) dari satu elektron."),
        "C4": ("Analisislah hasil pengamatan eksperimen penembakan partikel alfa ke lempeng emas tipis apabila sebagian besar partikel melewati bagian 'Ruang kosong' berlabel pada gambar!", "Mayoritas partikel alfa diteruskan lurus menembus atom tanpa dibelokkan karena sebagian besar atom hanyalah ruang kosong, hanya sedikit yang bertumbukan/dibelokkan inti positif."),
        "C5": ("Evaluasilah kelemahan fisik model atom Rutherford pada gambar menurut fisika klasik Maxwell yang mendorong lahirnya model atom Bohr!", "Menurut elektrodinamika klasik, elektron bermuatan negatif yang bergerak mengorbit dengan percepatan sentripetal seharusnya terus memancarkan energi dan akhirnya jatuh ke inti proton, tidak menjelaskan mengapa atom hidrogen stabil."),
    },
    "KIM_03": {
        "C1": ("Sebutkan tiga molekul atau produk reaksi berikatan kovalen koordinasi yang ditampilkan pada gambar!", "Molekul aduksi NH3BF3 (hasil reaksi NH3 + BF3), asam nitrat (HNO3), dan sulfur trioksida (SO3)."),
        "C2": ("Jelaskan perbedaan makna lambang garis tunggal lurus dengan panah tunggal (→) antara ikatan kovalen tunggal dan ikatan kovalen koordinasi pada skema struktur Lewis tersebut!", "Garis tunggal menandakan satu pasangan elektron ikatan yang disumbangkan masing-masing satu oleh kedua atom, sedangkan panah tunggal menunjuk dari atom pendonor sepasang elektron bebas ke atom akseptor pada ikatan kovalen koordinasi."),
        "C3": ("Tentukan atom pendonor dan atom akseptor pasangan elektron pada pembentukan ikatan kovalen koordinasi dalam molekul NH3BF3 serta jumlah ikatan kovalen koordinasi pada molekul SO3 sesuai diagram!", "Pada NH3BF3, atom N pada NH3 menjadi pendonor dan atom B pada BF3 menjadi akseptor; pada gambar struktur Lewis SO3 tampak satu panah ikatan kovalen koordinasi (atau dua bila digambarkan dengan aturan oktet murni, pada diagram S menjadi pusat donor satu panah koordinasi menuju O bawah)."),
        "C4": ("Analisislah mengapa molekul NH3 mampu membentuk ikatan kovalen koordinasi dengan BF3 sementara molekul CH4 tidak dapat melakukannya!", "Atom nitrogen pada NH3 memiliki sepasang elektron bebas yang dapat didonorkan kepada atom boron pada BF3 yang orbital valensinya masih kosong (belum oktet), sedangkan karbon pada CH4 tidak memiliki pasangan elektron bebas."),
        "C5": ("Evaluasilah pernyataan bahwa setelah ikatan kovalen koordinasi terbentuk dalam molekul NH3BF3, atom boron tetap kekurangan elektron dan tidak memenuhi aturan oktet!", "Pernyataan salah karena setelah menerima sepasang elektron bebas dari atom N, atom boron kini dikelilingi 4 pasangan (8 elektron valensi) sehingga memenuhi kaidah oktet."),
    },
    "KIM_04": {
        "C1": ("Sebutkan dua rumus kimia senyawa yang mengalami ikatan hidrogen serta simbol muatan parsial yang tertera pada gambar!", "Molekul H2O dan HF, dengan muatan parsial δ+ (positif parsial) dan δ- (negatif parsial)."),
        "C2": ("Jelaskan bagaimana ikatan hidrogen terbentuk antarmolekul air (H2O) dan antarmolekul hidrogen fluorida (HF) berdasarkan lambang δ+ dan δ- pada gambar!", "Gaya tarik antarmolekul terjadi antara atom H yang bermuatan parsial positif (δ+) dengan atom sangat elektronegatif O atau F bermuatan parsial negatif (δ-) pada molekul tetangganya."),
        "C3": ("Tentukan maksimal berapa banyak ikatan hidrogen yang tampak mengelilingi satu molekul pusat H2O pada bagian atas diagram!", "Satu molekul pusat H2O membentuk ikatan hidrogen dengan empat molekul H2O tetangganya (dua melalui atom H δ+ dan dua melalui pasangan elektron atom O δ-)."),
        "C4": ("Analisislah mengapa keberadaan jaringan empat arah ikatan hidrogen pada molekul H2O mengakibatkan titik didih air jauh lebih tinggi daripada H2S meskipun massa molekul H2O lebih kecil!", "Jaringan ikatan hidrogen antar-H2O jauh lebih kuat dibanding gaya antarmolekul dipol-dipol biasa pada H2S sehingga diperlukan energi kalor jauh lebih besar untuk memisahkan molekul air menjadi fase uap."),
        "C5": ("Evaluasilah argumen bahwa ikatan hidrogen bertanda garis putus-putus pada diagram memiliki kekuatan yang sama besar dengan ikatan kovalen O-H di dalam molekul air!", "Argumen tidak tepat karena ikatan hidrogen hanyalah gaya tarik antarmolekul (jauh lebih lemah, sekitar 5–10% dari kekuatan ikatan kovalen intramolekuler O-H yang berbagi elektron langsung)."),
    },
    "KIM_05": {
        "C1": ("Sebutkan tiga komponen peralatan serta nama kedua zat pereaksi yang diberi label pada skema set alat titrasi asam basa!", "Buret (dipasang pada statif), labu Erlenmeyer, Titran NaOH(aq), dan Titrat HCl(aq)."),
        "C2": ("Jelaskan fungsi buret bertakaran serta penyebab larutan HCl(aq) dalam labu Erlenmeyer pada gambar berubah warna menjadi merah muda!", "Buret digunakan untuk meneteskan serta mengukur volume titran NaOH(aq) secara teliti ke dalam HCl(aq); warna merah muda menandakan indikator asam-basa (seperti fenolftalein) mendekati/mencapai titik akhir titrasi saat suasana menjadi netral-basa."),
        "C3": ("Jika 25 mL larutan titrat HCl(aq) pada labu Erlenmeyer tepat dititrasi hingga merah muda oleh 20 mL titran NaOH(aq) 0,1 M, hitunglah molaritas HCl(aq) tersebut!", "Menggunakan Ma·Va·1 = Mb·Vb·1 -> Ma = (0,1 × 20) / 25 = 0,08 M."),
        "C4": ("Analisislah apa dampak terhadap hasil perhitungan konsentrasi HCl(aq) apabila saat melakukan titrasi seperti gambar, praktikan lupa mengeluarkan gelembung udara di ujung keran buret sebelum membaca volume akhir!", "Sebagian ruang di ujung buret ditempati udara sehingga volume NaOH(aq) yang tercatat seolah lebih besar daripada volume riil yang masuk ke Erlenmeyer, menyebabkan nilai molaritas HCl terhitung menjadi terlalu tinggi."),
        "C5": ("Evaluasilah ketepatan penggunaan indikator fenolftalein jika titrasi antara basa kuat NaOH(aq) dan asam kuat HCl(aq) dihentikan tepat saat warna merah muda sangat pekat bertahan lama alih-alih merah muda pucat!", "Kurang teliti karena merah muda pekat menunjukkan kelebihan titran NaOH berlebih melewati titik ekivalen (over-titration), sehingga pengukuran volume titik akhir melampaui volume ekivalen sebenarnya."),
    },
    "KIM_06": {
        "C1": ("Sebutkan perbedaan komponen wadah dan perlengkapan utama antara kalorimeter bom (kiri) dan kalorimeter sederhana (kanan) pada gambar!", "Kalorimeter bom memiliki wadah tertutup berisi oksigen atmosfer, air rendaman, kawat pemicu, pengaduk, dan termometer; kalorimeter sederhana menggunakan wadah Styrofoam terbuka/berpenutup sederhana dengan termometer dan pengaduk."),
        "C2": ("Jelaskan fungsi kawat pemicu dan pasokan oksigen atmosfer pada kalorimeter bom dibandingkan wadah Styrofoam pada kalorimeter sederhana!", "Kawat pemicu menyulut pembakaran sempurna sampel di dalam ruang beroksigen tinggi pada volume tetap, sedangkan wadah Styrofoam pada kalorimeter sederhana mengisolasi kalor reaksi larutan pada tekanan tetap."),
        "C3": ("Menggunakan prinsip kalorimeter sederhana bermassa air m = 100 g (c = 4,2 J/g·°C) yang mengalami kenaikan suhu ΔT dari 25°C menjadi 30°C saat reaksi campuran berlangsung, hitunglah kalor yang diserap larutan!", "q_larutan = m · c · ΔT = 100 × 4,2 × (30 - 25) = 2.100 J = 2,1 kJ."),
        "C4": ("Analisislah mengapa pengukuran nilai kalori bahan makanan lebih akurat menggunakan kalorimeter bom (gambar kiri) dibandingkan kalorimeter Styrofoam sederhana (gambar kanan)!", "Karena reaksi pembakaran makanan membutuhkan wadah tertutup bertekanan tinggi dan pasokan oksigen berlebih agar terbakar tuntas tanpa ada gas panas yang lolos ke udara seperti pada wadah Styrofoam sederhana."),
        "C5": ("Evaluasilah kesalahan sistematis apabila kalorimeter sederhana berwadah Styrofoam pada gambar digunakan mengukur kalor reaksi pembakaran gas metana!", "Pengukuran akan gagal dan tidak valid karena reaksi pembakaran membutuhkan suhu tinggi serta sistem tertutup untuk menangkap seluruh kalor gas produk pembakaran yang akan melelehkan Styrofoam dan kabur ke lingkungan."),
    },
    "KIM_07": {
        "C1": ("Sebutkan komponen-komponen utama pada Sel Volta Zn-Cu yang tampak beserta label elektrolitnya pada gambar!", "Elektroda tembaga (Cu, kutub +) dalam larutan CuSO4(aq), elektroda seng (Zn, kutub -) dalam larutan ZnSO4(aq), jembatan garam, amperemeter (A), dan kabel berarah aliran elektron."),
        "C2": ("Jelaskan arah aliran elektron pada rangkaian luar serta fungsi jembatan garam yang menghubungkan dua gelas kimia tersebut!", "Elektron mengalir melalui kawat luar dan amperemeter dari anoda Zn (-) ke katoda Cu (+), sementara jembatan garam menyuplai ion untuk menjaga kenetralan muatan listrik kedua larutan elektrolit."),
        "C3": ("Diketahui potensial reduksi standar E°(Cu²+/Cu) = +0,34 V dan E°(Zn²+/Zn) = -0,76 V untuk sel pada gambar; hitunglah beda potensial sel standar (E°_sel) dan tentukan reaksi di anoda serta katoda!", "E°_sel = +0,34 - (-0,76) = +1,10 V; anoda (oksidasi): Zn -> Zn²+ + 2e-, katoda (reduksi): Cu²+ + 2e- -> Cu."),
        "C4": ("Analisislah perubahan penunjukan jarum amperemeter (A) serta massa masing-masing pelat Cu dan Zn setelah sel Volta beroperasi dalam waktu lama apabila jembatan garam diangkat!", "Begitu jembatan garam diangkat, rangkaian ionik terputus sehingga muatan tak seimbang menghentikan aliran elektron dan arus di amperemeter turun menjadi 0; sebelumnya massa Zn berkurang (teroksidasi) dan massa Cu bertambah."),
        "C5": ("Evaluasilah kesesuaian tanda kutub (+) pada elektroda Cu dan tanda kutub (-) pada elektroda Zn pada diagram sel Volta tersebut!", "Tanda kutub sudah benar karena pada sel Volta spontan anoda Zn tempat oksidasi melepas elektron bertindak sebagai kutub negatif (-), sedangkan katoda Cu tempat reduksi menarik elektron menjadi kutub positif (+)."),
    },
    "KIM_08": {
        "C1": ("Sebutkan persamaan reaksi kimia, sumbu vertikal, serta dua simbol energi aktivasi yang tertera pada grafik energi potensial reaksi!", "Persamaan reaksi H2(g) + Cl2(g) -> 2HCl(g), sumbu vertikal Energi potensial, serta simbol energi aktivasi tanpa katalis (Ea) dan dengan katalis (Ea')."),
        "C2": ("Jelaskan perbedaan antara kurva berwarna hitam (Ea) dan kurva berwarna biru (Ea') pada grafik tersebut dalam kaitannya dengan penambahan katalis!", "Kurva biru berlabel Ea' menunjukkan jalur reaksi baru dengan katalis yang memiliki puncak energi aktivasi lebih rendah sehingga reaksi berlangsung lebih cepat dibanding jalur kurva hitam Ea."),
        "C3": ("Tentukan apakah reaksi H2(g) + Cl2(g) -> 2HCl(g) pada grafik bersifat eksoterm atau endoterm berdasarkan perbandingan posisi energi reaktan dan produk!", "Bersifat eksoterm (ΔH < 0) karena tingkat energi potensial produk 2HCl(g) lebih rendah dibandingkan tingkat energi potensial reaktan H2(g) + Cl2(g)."),
        "C4": ("Analisislah mengapa penambahan katalis yang menurunkan Ea menjadi Ea' mempercepat laju pembentukan HCl tanpa mengubah selisih energi total (ΔH) antara reaktan dan produk!", "Katalis menyediakan jalur alternatif berenergi penghalang lebih rendah sehingga lebih banyak tumbukan molekul melampaui energi aktivasi, sementara posisi awal reaktan dan posisi akhir produk tidak berubah sehingga ΔH tetap konstan."),
        "C5": ("Evaluasilah kebenaran pernyataan bahwa katalis mempercepat reaksi karena meningkatkan energi potensial awal molekul reaktan H2(g) dan Cl2(g)!", "Pernyataan tidak tepat; terlihat pada grafik bahwa tingkat energi awal reaktan H2(g)+Cl2(g) sama persis pada kedua kurva—katalis bekerja dengan menurunkan puncak energi aktivasi (Ea menjadi Ea'), bukan menaikkan energi reaktan."),
    },
    "MAT_01": {
        "C1": ("Sebutkan koordinat ketiga titik sudut segitiga ABC beserta nama ketiga panjang sisinya pada bidang koordinat Kartesius gambar!", "Titik A(0, 0), B(c, 0), dan C(b cos A, b sin A) dengan panjang sisi a = BC, b = AC, dan c = AB."),
        "C2": ("Jelaskan mengapa koordinat titik C dapat dituliskan sebagai (b cos A, b sin A) bila titik A berada di pangkal koordinat (0, 0) dan sudut A terbentuk antara AB dan AC!", "Berdasarkan trigonometri segitiga siku-siku proyeksi dari C ke sumbu x, absis x = b cos A dan ordinat tinggi y = b sin A."),
        "C3": ("Jika b = 6, c = 10, dan besar sudut A = 60° pada gambar segitiga ABC, hitunglah koordinat titik C serta panjang sisi a!", "Koordinat C = (6 cos 60°, 6 sin 60°) = (3, 3√3); panjang a = √(6² + 10² - 2·6·10·cos 60°) = √(36 + 100 - 60) = √76 = 2√19."),
        "C4": ("Analisislah bagaimana rumus jarak antara dua titik B(c, 0) dan C(b cos A, b sin A) dapat menurunkan persamaan Aturan Kosinus a² = b² + c² - 2bc cos A!", "Kuadrat jarak BC² = (b cos A - c)² + (b sin A - 0)² = b²(cos²A + sin²A) - 2bc cos A + c² = b² + c² - 2bc cos A."),
        "C5": ("Evaluasilah apakah rumus koordinat C(b cos A, b sin A) tetap berlaku secara umum meskipun sudut A berupa sudut tumpul (90° < A < 180°) bukan sudut lancip seperti pada gambar!", "Tetap berlaku karena dalam trigonometri lingkaran satuan untuk sudut tumpul nilai cos A otomatis bernilai negatif (menggeser C ke kuadran II) dan sin A tetap positif."),
    },
    "MAT_02": {
        "C1": ("Sebutkan jumlah kotak grid pembentuk masing-masing persegi yang menempel pada sisi AB, sisi BC, dan sisi AC segitiga siku-siku di gambar!", "Persegi pada AB berukuran 3×3 (9 petak), persegi pada BC berukuran 4×4 (16 petak), dan persegi pada AC berukuran 5×5 (25 petak)."),
        "C2": ("Jelaskan bagaimana susunan tiga persegi pada gambar memvisualisasikan pembuktian Teorema Pythagoras untuk segitiga siku-siku ABC!", "Luas persegi miring pada sisi hipotenusa AC (25 petak) sama persis dengan jumlah luas dua persegi pada sisi siku-sikunya AB (9 petak) dan BC (16 petak), yakni 9 + 16 = 25."),
        "C3": ("Jika ukuran tiap sisi petak persegi kecil pada gambar mewakili panjang 2 cm, hitunglah panjang ketiga sisi segitiga ABC dan luas segitiga siku-siku ABC!", "AB = 3×2 = 6 cm, BC = 4×2 = 8 cm, AC = 5×2 = 10 cm; luas segitiga ABC = 1/2 × 6 × 8 = 24 cm²."),
        "C4": ("Analisislah apa yang terjadi terhadap perbandingan luas persegi sisi miring terhadap jumlah luas dua persegi lainnya apabila sudut B diperbesar dari 90° menjadi sudut tumpul!", "Jika sudut B > 90°, panjang sisi AC bertambah sehingga luas persegi miring AC² menjadi lebih besar daripada AB² + BC² (pertidaksamaan segitiga tumpul)."),
        "C5": ("Evaluasilah pernyataan bahwa hubungan luas AB² + BC² = AC² pada diagram berlaku untuk sembarang jenis segitiga meskipun sudut di titik B bukan 90°!", "Pernyataan tidak tepat karena kesamaan AB² + BC² = AC² khusus hanya berlaku pada segitiga siku-siku di B (atau sebagai kasus khusus Aturan Kosinus dengan cos 90° = 0)."),
    },
    "MAT_03": {
        "C1": ("Sebutkan label panjang sisi persegi besar luar serta label bagian segitiga dan persegi di dalam konfigurasi (i) dan (ii)!", "Panjang sisi persegi luar adalah (a + b); konfigurasi (i) memuat 4 segitiga siku-siku (1–4) dan persegi c², sedangkan konfigurasi (ii) memuat 4 segitiga (1–4) serta persegi a² dan b²."),
        "C2": ("Jelaskan ide pembuktian aljabar-geometris kesamaan luas daerah putih pada gambar (i) dan gambar (ii) untuk membuktikan c² = a² + b²!", "Karena kedua persegi besar memiliki luas sama (a + b)² dan sama-sama dikurangi 4 segitiga siku-siku kongruen (1, 2, 3, 4), sisa daerah putih c² pada (i) pasti sama luasnya dengan gabungan a² + b² pada (ii)."),
        "C3": ("Bila pada diagram (i) dan (ii) panjang a = 5 cm dan b = 12 cm, hitunglah luas total persegi besar (a+b)², luas total 4 segitiga siku-siku, serta panjang sisi miring c!", "Luas persegi besar = 17² = 289 cm²; luas 4 segitiga = 4 × (1/2 × 5 × 12) = 120 cm²; sehingga c² = 289 - 120 = 169 dan c = 13 cm."),
        "C4": ("Analisislah mengapa keempat sudut di antara segitiga 1, 2, 3, dan 4 pada gambar (i) dipastikan membentuk sudut siku-siku 90° sehingga daerah putih c² benar merupakan sebuah persegi!", "Karena jumlah dua sudut lancip setiap segitiga siku-siku adalah 90°, maka sudut pelurus pada sisi persegi luar (180° - 90°) tepat menyisakan sudut 90° di keempat sudut bangun putih berempat sisi sama c."),
        "C5": ("Evaluasilah kecukupan bukti visual gambar (i) saja tanpa gambar (ii) dengan menyusun rumus luas (a+b)² = c² + 4·(1/2 ab) secara aljabar!", "Gambar (i) saja sudah cukup membuktikan Teorema Pythagoras secara aljabar karena menjabarkan (a+b)² = a² + 2ab + b² = c² + 2ab menyisakan a² + b² = c², sementara gambar (ii) memperkuat intuisi visual tanpa aljabar."),
    },
    "MAT_04": {
        "C1": ("Sebutkan koordinat pusat lingkaran, titik singgung, nama garis singgung, serta panjang proyeksi sisi segitiga bantu pada diagram!", "Pusat lingkaran P(a, b), titik singgung T(x1, y1), garis singgung g, dengan panjang proyeksi horizontal (x1 - a) dan vertikal (y1 - b)."),
        "C2": ("Jelaskan hubungan sudut antara ruas garis jari-jari PT dengan garis singgung g pada titik T(x1, y1) menurut sifat geometri lingkaran di gambar!", "Jari-jari PT yang menghubungkan pusat P(a, b) ke titik singgung T(x1, y1) selalu tegak lurus (membentuk sudut 90°) terhadap garis singgung g."),
        "C3": ("Diketahui pusat lingkaran P(2, 3) dan titik singgungnya pada lingkaran T(5, 7) seperti konfigurasi gambar; hitunglah jari-jari r lingkaran dan gradien garis singgung g!", "r = √((5-2)² + (7-3)²) = 5; gradien jari-jari m_PT = (7-3)/(5-2) = 4/3, sehingga gradien garis singgung g yang tegak lurus adalah m_g = -3/4."),
        "C4": ("Analisislah bagaimana hubungan kemiringan tegak lurus m_PT × m_g = -1 menghasilkan persamaan garis singgung (x1 - a)(x - a) + (y1 - b)(y - b) = r²!", "Dari (y - y1) = -((x1 - a)/(y1 - b))(x - x1) dan substitusi T(x1, y1) pada lingkaran (x1-a)² + (y1-b)² = r², diperoleh (x1 - a)(x - a) + (y1 - b)(y - b) = r²."),
        "C5": ("Evaluasilah apakah pernyataan bahwa garis g tetap tegak lurus dengan jari-jari PT benar apabila garis g memotong lingkaran di dua titik yang berbeda (garis tali busur) alih-alih menyinggung di satu titik T!", "Tidak benar; jika garis memotong lingkaran di dua titik (garis sekan), sudut perpotongannya dengan jari-jari ke salah satu titik potong bukan 90° karena pusat P tidak berada pada jarak minimum tepat di satu titik."),
    },
    "MAT_05": {
        "C1": ("Sebutkan banyaknya sektor sama besar pada diagram lingkaran pertama (kiri atas) serta ukuran jari-jari lingkaran satuan pada dua diagram bawah!", "Lingkaran kiri atas terbagi menjadi 10 sektor sama besar; dua diagram bawah berpusat di O(0, 0) dengan jari-jari satuan bernilai 1."),
        "C2": ("Jelaskan makna tanda panah lengkung berlawanan arah jarum jam lebih dari satu lingkaran penuh pada diagram kanan bawah di gambar!", "Panah lengkung tersebut menunjukkan sudut posisi baku bernilai lebih dari 360° (atau > 2π radian), yaitu satu putaran penuh ditambah kelebihan sudut pada kuadran III."),
        "C3": ("Tentukan besar sudut empat bagian yang diapit panah merah muda pada lingkaran kiri atas (yang terbagi 10 juring sama besar) dalam satuan derajat dan radian!", "4/10 × 360° = 144°, atau dalam radian 4/10 × 2π = 4π/5 rad."),
        "C4": ("Bandingkan sudut pusat lingkaran kiri bawah yang menunjuk tepat arah sumbu x negatif dengan lingkaran kanan atas pada gambar, lalu analisislah konversi putarannya ke radian!", "Sudut pada diagram kiri bawah merupakan tepat setengah putaran (180° = π rad), sedangkan diagram kanan atas menunjukkan sudut pada kuadran III (sekitar 210°–225° atau > π rad dan < 3π/2 rad)."),
        "C5": ("Evaluasilah pernyataan bahwa setiap sudut yang ukurannya melebihi 360° seperti pada diagram kanan bawah memiliki posisi sisi akhir (koterminal) yang identik dengan sudut antara 0° sampai 360°!", "Pernyataan tersebut benar karena setiap tambahan kelipatan 360° (2π rad) mengembalikan sisi terminal sudut tepat ke posisi yang sama pada lingkaran satuan."),
    },
    "MAT_06": {
        "C1": ("Sebutkan tiga persamaan fungsi trigonometri yang digambarkan kurvanya beserta titik-titik nilai x berlabel pada sumbu mendatar!", "Fungsi y = sin x, g(x) = sin(π/2 - x), dan y = sin(x - π/2), dengan label sumbu x: π/2, π, 3π/2, 2π, dan 5π/2."),
        "C2": ("Jelaskan pergeseran fase horizontal antara kurva abu-abu y = sin x dengan kurva biru-hijau y = sin(x - π/2) pada grafik tersebut!", "Kurva y = sin(x - π/2) merupakan hasil pergeseran grafik y = sin x sejauh π/2 satuan ke kanan pada sumbu x."),
        "C3": ("Berdasarkan persamaan dan grafik g(x) = sin(π/2 - x) pada gambar, hitunglah nilai g(0), g(π/2), dan g(π) serta periode satu gelombang penuh kurva y = sin x!", "g(0) = sin(π/2) = 1, g(π/2) = sin(0) = 0, dan g(π) = sin(-π/2) = -1; periode satu gelombang adalah 2π."),
        "C4": ("Analisislah hubungan antara kurva merah muda g(x) = sin(π/2 - x) dengan kurva biru-hijau y = sin(x - π/2) pada grafik sepanjang interval 0 hingga 2π!", "Keduanya berlawanan tanda tepat sepanjang domain karena sin(π/2 - x) = cos x sedangkan sin(x - π/2) = -cos x, sehingga grafiknya saling bercermin terhadap sumbu x."),
        "C5": ("Evaluasilah kesetaraan identitas bahwa kurva merah muda g(x) = sin(π/2 - x) pada diagram identik dengan grafik fungsi kosinus y = cos x!", "Benar karena berdasar sudut berelasi trigonometri sin(π/2 - x) = cos x, yang sesuai dengan kurva merah muda bernilai 1 saat x=0, 0 saat x=π/2, dan -1 saat x=π."),
    },
    "MAT_07": {
        "C1": ("Sebutkan unsur-unsur penting parabola yang diberi label pada gambar irisan kerucut tersebut!", "Titik Fokus F(0, p), Titik Puncak (di pangkal (0, 0)), dan Garis arah (direktriks)."),
        "C2": ("Jelaskan bagaimana sudut pemotongan bidang datar terhadap kerucut (kiri gambar) menghasilkan irisan berbentuk parabola yang membuka ke atas pada bidang koordinat (kanan gambar)!", "Bidang pemotong memiring sejajar tepat dengan salah satu garis pelukis kerucut sehingga hanya memotong satu bagian selimut kerucut membentuk kurva terbuka parabola."),
        "C3": ("Jika Titik Fokus F(0, p) pada parabola berpusat puncak (0, 0) bernilai p = 3, tentukan koordinat Fokus, persamaan garis arah (direktriks), serta persamaan parabolanya!", "Fokus F(0, 3), garis direktriks y = -3, dan persamaan parabola x² = 4py = 12y."),
        "C4": ("Analisislah definisi geometris hubungan jarak setiap titik (x, y) pada kurva parabola biru terhadap Titik Fokus F(0, p) dan Garis arah (direktriks)!", "Setiap titik pada kurva parabola memiliki jarak ke Titik Fokus F(0, p) tepat sama dengan jarak tegak lurusnya ke garis direktriks y = -p."),
        "C5": ("Evaluasilah apa yang terjadi pada bentuk dan lebar bukaan grafik parabola x² = 4py jika jarak p antara Titik Puncak dan Titik Fokus F(0, p) diperbesar menjadi tiga kali lipat!", "Karena 4p membesar tiga kali lipat, parabola semakin landai/terbuka lebar sehingga jarak kedua cabang terhadap sumbu y menjadi lebih besar untuk ketinggian y yang sama."),
    },
    "MAT_08": {
        "C1": ("Sebutkan nama kedua bangun datar segilima beserta label seluruh titik sudutnya sebelum dan sesudah transformasi pada bidang koordinat gambar!", "Bangun asal biru AMBON dengan titik sudut A, M, B, O, N dan bayangannya A'M'B'O'N' berwarna merah muda."),
        "C2": ("Jelaskan skala petak sumbu koordinat Kartesius pada gambar dan tentukan koordinat titik A, M, B, O, dan N berdasarkan grid!", "Setiap 1 petak mewakili 1 satuan (tanda label 2 terletak dua petak dari 0), sehingga A(-1, 5), M(0, 3), B(-2, 0), O(-3, 1), dan N(-3, 3)."),
        "C3": ("Baca koordinat bayangan A'(4, -2), M'(3, 0), B'(5, 3), O'(6, 2), dan N'(6, 0) pada gambar, lalu hitunglah panjang segmen sisi tegak NO dan bayangannya N'O'!", "Panjang NO = |3 - 1| = 2 satuan dan panjang N'O' = |2 - 0| = 2 satuan (ukuran sisi tetap terjaga pada transformasi kaku)."),
        "C4": ("Analisislah rangkaian transformasi kaku yang membawa segilima AMBON menuju bayangannya A'M'B'O'N' berdasarkan perubahan posisi tiap titik sudut!", "Bangun AMBON diputar 180° mengelilingi pusat (1,5; 1,5) — atau ekuivalen dengan pencerminan terhadap garis x = 1,5 dilanjutkan pencerminan terhadap garis y = 1,5 — mengikuti pemetaan (x, y) -> (3 - x, 3 - y)."),
        "C5": ("Evaluasilah pernyataan bahwa bayangan A'M'B'O'N' dapat diperoleh cukup dengan satu kali pencerminan langsung terhadap sumbu y tanpa disertai translasi atau pencerminan lain!", "Pernyataan tidak tepat karena pencerminan terhadap sumbu y saja mengubah (x, y) menjadi (-x, y) sehingga orientasi vertikal titik A tetap berada di y = +5 di kuadran I, bukan berbalik ke y = -2 di titik A'(4, -2)."),
    },
}


def main() -> None:
    manifest = json.loads((ROOT_DIR / "data" / "test_locked" / "test_locked_manifest.json").read_text(encoding="utf-8"))
    by_id = {r["sample_id"]: r for r in manifest["records"]}
    assert len(ITEMS) == 32, f"Expected 32 test images, got {len(ITEMS)}"

    rows: list[dict[str, Any]] = []
    for sid, level_map in ITEMS.items():
        meta = by_id[sid]
        for lvl in ("C1", "C2", "C3", "C4", "C5"):
            q_txt, a_txt = level_map[lvl]
            ver = LexicalVerifier.verify(q_txt, lvl)
            assert ver["is_valid"], f"LexicalVerifier failed on {sid}/{lvl}: {ver['error_reason']}"
            rows.append({
                "id": f"{sid}_{lvl}",
                "sample_id": sid,
                "subject": meta["subject_name"],
                "bloom_level": lvl,
                "image_path": meta["locked_image_path"],
                "image_sha256": meta["locked_sha256"],
                "dhash_hex": meta["dhash_hex"],
                "width": meta["width"],
                "height": meta["height"],
                "question": q_txt,
                "answer": a_txt,
                "matched_kko": ver["matched_kko"],
                "source_book_title": meta["source_book_title"],
                "source_caption": meta["caption"],
                "class": meta["class"],
                "page": meta["page"],
            })

    out_path = ROOT_DIR / "data" / "test_locked" / "test_reference_160.jsonl"
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} verified Kurikulum Merdeka test reference pairs -> {out_path}")


if __name__ == "__main__":
    main()
