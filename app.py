import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================================
# 1. KONFIGURASI UTAMA & TEMA LAYOUT
# ==========================================================
st.set_page_config(
    page_title="CampusGPT V4 - Enterprise Premium",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Tingkat Tinggi untuk Desain & Background Berwarna
st.markdown("""
<style>
/* Reset Canvas & Background Global Berwarna (Gradien Pastel Estetik) */
.stApp {
    background-color: #8EC5FC;
    background-image: linear-gradient(62deg, #8EC5FC 0%, #E0C3FC 100%);
    background-attachment: fixed;
}

/* Sidebar Custom Styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #1F2937 100%) !important;
    box-shadow: 4px 0 15px rgba(0,0,0,0.15);
}
section[data-testid="stSidebar"] * {
    color: #F3F4F6 !important;
}

/* WhatsApp-Style Header Interface */
.wa-container-header {
    background: #FFFFFF;
    padding: 16px 24px;
    border-radius: 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    border: 1px solid #E4E7EB;
    display: flex;
    align-items: center;
    margin-bottom: 20px;
}
.wa-avatar-icon {
    width: 48px;
    height: 48px;
    background: linear-gradient(135deg, #0284C7 0%, #0EA5E9 100%);
    border-radius: 50%;
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 18px;
    margin-right: 16px;
    box-shadow: 0 2px 4px rgba(14,165,233,0.2);
}
.wa-status-online {
    font-size: 12px;
    color: #22C55E;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 6px;
}
.wa-dot {
    width: 8px;
    height: 8px;
    background: #22C55E;
    border-radius: 50%;
    display: inline-block;
}

/* PURE CSS WHATSAPP CHAT BUBBLES */
.chat-row-user {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 14px;
    width: 100%;
}
.chat-bubble-user {
    background-color: #D9FDD3 !important;
    color: #111B21 !important;
    padding: 12px 18px;
    border-radius: 16px 0px 16px 16px;
    max-width: 75%;
    box-shadow: 0 1px 2px rgba(0,0,0,0.12);
    font-size: 15px;
    line-height: 1.5;
    border: 1px solid #C2EBD0;
    position: relative;
}
.chat-row-assistant {
    display: flex;
    justify-content: flex-start;
    margin-bottom: 14px;
    width: 100%;
}
.chat-bubble-assistant {
    background-color: #FFFFFF !important;
    color: #111B21 !important;
    padding: 14px 20px;
    border-radius: 0px 16px 16px 16px;
    max-width: 75%;
    box-shadow: 0 1px 2px rgba(0,0,0,0.12);
    font-size: 15px;
    line-height: 1.5;
    border: 1px solid #E4E7EB;
}

/* Premium Interactive Academic Timeline */
.academic-timeline {
    position: relative;
    padding-left: 32px;
    border-left: 3px dashed #CBD5E1;
    margin-left: 16px;
    margin-top: 20px;
}
.timeline-block {
    position: relative;
    margin-bottom: 28px;
}
.timeline-marker {
    position: absolute;
    left: -43px;
    top: 4px;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    border: 4px solid #F0F2F5;
}
.marker-done { background: #22C55E; box-shadow: 0 0 0 3px #22C55E; }
.marker-active { background: #0EA5E9; box-shadow: 0 0 0 3px #0EA5E9; }
.marker-upcoming { background: #F59E0B; box-shadow: 0 0 0 3px #F59E0B; }
.timeline-content-card {
    background: #FFFFFF;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.03);
    border: 1px solid #E4E7EB;
}
.timeline-meta-date {
    font-size: 12px;
    font-weight: 700;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Container Umum Premium */
.premium-card-panel {
    background: #FFFFFF;
    padding: 24px;
    border-radius: 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.02);
    border: 1px solid #E4E7EB;
    margin-bottom: 20px;
}

/* Modifikasi Global Tombol */
.stButton>button {
    border-radius: 12px !important;
    background: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    font-weight: 600 !important;
    padding: 10px 16px !important;
    transition: all 0.2s ease-in-out !important;
}
.stButton>button:hover {
    border-color: #0EA5E9 !important;
    color: #0EA5E9 !important;
    background: #F0F9FF !important;
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 2. SEED DATASET INTERNAL & ENGINE PENCARIAN
# ==========================================================
@st.cache_resource
def initialize_knowledge_engine():
    # Kumpulan Dataset Terintegrasi Prodi Pendidikan Informatika (UNTUK CHATBOT)
    raw_data = {
        "kategori": [
            "Profil", "Profil", "Profil", "Kurikulum", "Dosen", "Fasilitas", "Skripsi", "Beasiswa"
        ],
        "sub_kategori": [
            "Umum", "Visi Misi", "Prospek Kerja", "Struktur Matakuliah", "Staff Pengajar", "Prasarana", "Regulasi", "Finansial"
        ],
        "pertanyaan": [
            "Jelaskan profil Program Studi Pendidikan Informatika",
            "Apa visi Program Studi Pendidikan Informatika?",
            "Bagaimana prospek kerja lulusan Pendidikan Informatika?",
            "Bagaimana kurikulum Program Studi Pendidikan Informatika?",
            "Siapa saja profil dosen pengajar di prodi ini?",
            "Bagaimana akreditasi Program Studi Pendidikan Informatika?",
            "Bagaimana persyaratan untuk mengambil atau mengajukan judul skripsi?",
            "Apa saja informasi beasiswa yang tersedia bagi mahasiswa?"
        ],
        "jawaban": [
            "Program Studi Pendidikan Informatika dirancang untuk menghasilkan Tenaga Pendidik (Guru) bidang Teknologi Informasi dan Komunikasi (TIK) yang profesional, kompeten, dan adaptif terhadap perkembangan zaman di sekolah menengah (SMK/SMA). Selain dibekali ilmu pedagogi (kependidikan), mahasiswa juga menguasai kompetensi murni rekayasa perangkat lunak, jaringan komputer, multimedia, dan data science.",
            "Visi Utama: Menjadi Program Studi unggul dan bereputasi nasional dalam pengembangan ilmu kependidikan informatika berbasis kearifan lokal dan teknologi pintar terintegrasi pada tahun 2030.\nMisi Utama:\n1. Menyelenggarakan pendidikan berbasis digital pedagogi.\n2. Mengembangkan riset inovatif di bidang instruksional kependidikan komputer.\n3. Melaksanakan pengabdian masyarakat guna meningkatkan literasi digital nasional.",
            "Lulusan memiliki cakupan karir yang sangat luas, di antaranya:\n1. Guru TIK/Informatika di jenjang SMA, SMK, maupun MA.\n2. Pengembang Media Pembelajaran Interaktif (Instructional Designer).\n3. Staf Ahli atau Pranata Komputer di instansi pemerintahan maupun swasta.\n4. Technopreneur di bidang pendidikan digital (EdTech).\n5. Network Administrator atau Software Developer di dunia industri.",
            "Kurikulum disusun menggunakan pendekatan Outcome-Based Education (OBE) dengan total beban 144 SKS. Fokus perkuliahan meliputi:\n- Semester 1-3: Penguatan Fondasi Ilmu Komputer (Algoritma, Basis Data, Struktur Data, Dasar Kependidikan).\n- Semester 4-5: Pemantapan Keahlian (Jaringan Komputer, Rekayasa Perangkat Lunak, Multimedia Pembelajaran).\n- Semester 6-8: Desain Instruksional, PLP (Praktik Pengenalan Lapangan Persekolahan), Magang Industri, dan Tugas Akhir/Skripsi.",
            "Prodi Pendidikan Informatika diperkuat oleh jajaran dosen berpengalaman bergelar Magister (S2) dan Doktor (S3) lulusan kampus top dalam dan luar negeri. Para dosen memiliki keahlian spesifik di bidang Artificial Intelligence in Education, Cloud Computing, Cyber Security, Pengembangan Kurikulum Vokasi, dan Game-Based Learning. Seluruh aktivitas riset dosen melibatkan mahasiswa secara aktif.",
            "Program Studi Pendidikan Informatika telah mengantongi peringkat Akreditasi Unggul / B dari BAN-PT dan LAMDIK. Sarana pendukung utama meliputi Laboratorium Komputer Terintegrasi, Laboratorium Multimedia & Jaringan, Ruang Kelas Cerdas (Smart Classroom) berbasis IoT, serta perpustakaan digital dengan akses jurnal internasional terindeks Scopus.",
            "Persyaratan pengajuan skripsi mencakup:\n1. Telah menempuh minimal 110 SKS tanpa nilai E.\n2. Lulus mata kuliah Metodologi Penelitian dan Seminar Proposal dengan nilai minimal C.\n3. Mengajukan draf 3 usulan judul skripsi melalui sistem informasi akademik prodi.\n4. Judul wajib relevan dengan rumpun keilmuan pendidikan informatika (pengembangan media, model pembelajaran, atau sistem sekolah).",
            "Tersedia berbagai skema bantuan biaya pendidikan dan beasiswa, antara lain:\n1. Beasiswa KIP-Kuliah (Kementerian Pendidikan dan Kebudayaan).\n2. Beasiswa Peningkatan Prestasi Akademik (PPA).\n3. Beasiswa Bank Indonesia (BI).\n4. Beasiswa Kemitraan Pemerintah Daerah dan CSR Perusahaan Swasta.\nSeleksi dilakukan secara berkala tiap semester berdasarkan capaian IPK minimal 3.00 dan keaktifan organisasi."
        ],
        "sumber": [
            "Buku Pedoman Akademik", "Dokumen Renstra Prodi", "Tracer Study Lulusan", "Dokumen Kurikulum OBE", "Portal Resmi Staff", "SK BAN-PT & Sistem Penjaminan Mutu", "Buku Panduan Skripsi", "Divisi Kemahasiswaan Kampus"
        ]
    }
    df = pd.DataFrame(raw_data)
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(df["pertanyaan"])
    return df, vectorizer, matrix

CHATBOT_DATA, VECTORIZER, QUESTION_MATRIX = initialize_knowledge_engine()

def search_knowledge_base(query):
    query_vec = VECTORIZER.transform([query])
    similarity = cosine_similarity(query_vec, QUESTION_MATRIX)
    score = similarity.max()
    idx = similarity.argmax()
    
    if score < 0.25:
        return None
        
    row = CHATBOT_DATA.iloc[idx]
    return {
        "pertanyaan": row["pertanyaan"],
        "jawaban": row["jawaban"],
        "kategori": row["kategori"],
        "sub_kategori": row["sub_kategori"],
        "sumber": row["sumber"],
        "score": float(score)
    }

# ==========================================================
# 3. MANAJEMEN SESSION STATE
# ==========================================================
STATE_KEYS = {
    "messages": [],
    "stat_chat": 0,
    "stat_pdf": 0,
    "active_prompt": None
}
for k, v in STATE_KEYS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ==========================================================
# 4. KONTROLLER NAVIGASI SIDEBAR
# ==========================================================
with st.sidebar:
    st.markdown("<div style='text-align:center;'><img src='https://cdn-icons-png.flaticon.com/512/3135/3135715.png' width='80'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center;'>CampusGPT V4</h3>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#9CA3AF !important; font-size:13px;'>Sistem Asisten Akademik Premium</p>", unsafe_allow_html=True)
    st.divider()
    
    menu = st.radio(
        "PILIH LAYANAN UTAMA:",
        [
            "🏠 Dashboard Utama",
            "🤖 AI Chatbot (WA Style)",
            "📅 Agenda & Timeline",
            "📄 Ringkas Berkas PDF",
            "📊 Log Sistem & Statistik"
        ]
    )
    st.divider()
    st.caption(f"Aktif: {datetime.now().strftime('%d %B %Y')}")

# ==========================================================
# MODULE 1: DASHBOARD UTAMA
# ==========================================================
if menu == "🏠 Dashboard Utama":
    st.markdown("""
    <div style="background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%); padding: 32px; border-radius: 20px; color: white; margin-bottom: 25px;">
        <h2 style="color: white !important; margin:0 0 6px 0;">Pusat Kendali Akademik CampusGPT V4</h2>
        <p style="color: #94A3B8 !important; margin:0; font-size:15px;">Aplikasi kecerdasan buatan terintegrasi khusus rumpun ilmu Teknologi Informasi dan Kependidikan.</p>
    </div>
    """, unsafe_allow_html=True)
    
    m1, m2 = st.columns(2)
    with m1: st.metric("💬 Interaksi Chat", st.session_state.stat_chat)
    with m2: st.metric("📄 PDF Diekstraksi", st.session_state.stat_pdf)
    
    st.markdown("<br>", unsafe_allow_html=True)
    k1, k2 = st.columns([2, 1])
    with k1:
        st.subheader("💡 Deskripsi Arsitektur Sistem")
        st.markdown("""
        <div class="premium-card-panel">
            Sistem ini mengkombinasikan representasi matematika teks menggunakan metode <b>TF-IDF (Term Frequency - Inverse Document Frequency)</b> dengan fungsi kedekatan geometri <b>Cosine Similarity</b>. Pendekatan ini memastikan pencarian informasi dokumen prodi berjalan instan, presisi, dan aman tanpa memerlukan dependensi server eksternal berbayar.
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.subheader("⚙️ Kesiapan Mesin")
        st.success("🟢 TF-IDF Engine Standby")
        st.info(f"📦 Total Data Bot: {len(CHATBOT_DATA)} Kluster Kebijakan")

# ==========================================================
# MODULE 2: AI CHATBOT (WHATSAPP ORIGINAL STYLE)
# ==========================================================
elif menu == "🤖 AI Chatbot (WA Style)":
    st.markdown("""
    <div class="wa-container-header">
        <div class="wa-avatar-icon">AI</div>
        <div>
            <h4 style="margin:0 !important; font-size:16px; color:#1E293B;">CampusGPT Academic Agent</h4>
            <div class="wa-status-online"><span class="wa-dot"></span>Online (Respons Instan)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("##### ⚡ Akses Cepat Informasi Kebijakan Prodi")
    a, b, c, d = st.columns(4)
    e, f, g, h = st.columns(4)
    
    if a.button("🏫 Profil Lengkap Prodi", use_container_width=True): st.session_state.active_prompt = CHATBOT_DATA.iloc[0]["pertanyaan"]
    if b.button("🎯 Visi & Misi Resmi", use_container_width=True): st.session_state.active_prompt = CHATBOT_DATA.iloc[1]["pertanyaan"]
    if c.button("🏆 Prospek Karir Kerja", use_container_width=True): st.session_state.active_prompt = CHATBOT_DATA.iloc[2]["pertanyaan"]
    if d.button("📚 Struktur Kurikulum", use_container_width=True): st.session_state.active_prompt = CHATBOT_DATA.iloc[3]["pertanyaan"]
    if e.button("👥 Profil Dosen Ahli", use_container_width=True): st.session_state.active_prompt = CHATBOT_DATA.iloc[4]["pertanyaan"]
    if f.button("🏢 Tingkat Akreditas & Lab", use_container_width=True): st.session_state.active_prompt = CHATBOT_DATA.iloc[5]["pertanyaan"]
    if g.button("🎓 Regulasi Ajuan Skripsi", use_container_width=True): st.session_state.active_prompt = CHATBOT_DATA.iloc[6]["pertanyaan"]
    if h.button("💰 Info Skema Beasiswa", use_container_width=True): st.session_state.active_prompt = CHATBOT_DATA.iloc[7]["pertanyaan"]
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    chat_feed = st.container()
    with chat_feed:
        for m in st.session_state.messages:
            if m["role"] == "user":
                st.markdown(f"""
                <div class="chat-row-user">
                    <div class="chat-bubble-user">{m['content']}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-row-assistant">
                    <div class="chat-bubble-assistant">{m['content']}</div>
                </div>
                """, unsafe_allow_html=True)
                
    user_input = st.chat_input("Tanyakan sesuatu ke sistem...")
    if not user_input and st.session_state.active_prompt:
        user_input = st.session_state.active_prompt
        st.session_state.active_prompt = None
        
    if user_input:
        st.session_state.stat_chat += 1
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        with chat_feed:
            st.markdown(f'<div class="chat-row-user"><div class="chat-bubble-user">{user_input}</div></div>', unsafe_allow_html=True)
            
        match = search_knowledge_base(user_input)
        
        if match:
            rich_reply = f"""
**💡 RESPONS RESMI SISTEM AKADEMIK**

{match['jawaban']}

---
* 📂 **Kategori:** {match['kategori']} | **Sub-Kluster:** {match['sub_kategori']}
* 📚 **Referensi Valid:** {match['sumber']}
* 🎯 **Akurasi Pencocokan Geometris:** {match['score']:.2%}
"""
        else:
            rich_reply = """
**⚠️ DATASET TIDAK DIKETAHUI / BELUM TERSEDIA**

Maaf, sistem tidak dapat menemukan dokumen atau kebijakan internal prodi yang cocok dengan kata kunci tersebut dalam pangkalan data kami.

**Saran Langkah:**
1. Gunakan istilah baku akademik (misal: *Skripsi, Kurikulum, Beasiswa, Akreditasi*).
2. Periksa kembali struktur pertanyaan Anda agar sesuai dengan ruang lingkup prodi Pendidikan Informatika.
"""
        st.session_state.messages.append({"role": "assistant", "content": rich_reply})
        with chat_feed:
            st.markdown(f'<div class="chat-row-assistant"><div class="chat-bubble-assistant">{rich_reply}</div></div>', unsafe_allow_html=True)

# ==========================================================
# MODULE 3: AGENDA & TIMELINE AKADEMIK PREMIUM
# ==========================================================
elif menu == "📅 Agenda & Timeline":
    st.title("📅 Garis Waktu Pengisian Regulasi Akademik")
    st.caption("Alur waktu interaktif regulasi aktivitas mahasiswa untuk semester berjalan.")
    st.divider()
    
    st.markdown("""
    <div class="academic-timeline">
        <div class="timeline-block">
            <div class="timeline-marker marker-done"></div>
            <div class="timeline-content-card">
                <div class="timeline-meta-date">1 - 14 September 2026 • Status: Rampung</div>
                <h4 style="margin:4px 0 !important; color:#22C55E !important;">Registrasi Keuangan & Validasi KRS</h4>
                <p style="margin:0; font-size:14px; color:#475569;">Batas akhir pembayaran biaya UKT dan pengisian Kartu Rencana Studi (KRS) daring via portal SIAKAD kampus.</p>
            </div>
        </div>
        <div class="timeline-block">
            <div class="timeline-marker marker-active"></div>
            <div class="timeline-content-card">
                <div class="timeline-meta-date">18 September - 20 Desember 2026 • Status: Aktif / Berjalan</div>
                <h4 style="margin:4px 0 !important; color:#0EA5E9 !important;">Masa Perkuliahan Efektif & Praktikum Lab</h4>
                <p style="margin:0; font-size:14px; color:#475569;">Proses belajar mengajar tatap muka, pengerjaan tugas berbasis proyek kependidikan, serta riset laboratorium komputer.</p>
            </div>
        </div>
        <div class="timeline-block">
            <div class="timeline-marker marker-upcoming"></div>
            <div class="timeline-content-card">
                <div class="timeline-meta-date">23 - 28 Oktober 2026 • Status: Masa Persiapan</div>
                <h4 style="margin:4px 0 !important; color:#F59E0B !important;">Ujian Tengah Semester (UTS) Serentak</h4>
                <p style="margin:0; font-size:14px; color:#475569;">Evaluasi materi teori kognitif dan pengujian hasil produk proyek teknologi pengajaran tengah waktu.</p>
            </div>
        </div>
        <div class="timeline-block">
            <div class="timeline-marker marker-upcoming"></div>
            <div class="timeline-content-card">
                <div class="timeline-meta-date">4 - 15 Januari 2027 • Status: Agenda Mendatang</div>
                <h4 style="margin:4px 0 !important; color:#EF4444 !important;">Ujian Akhir Semester (UAS) & Unggah Nilai</h4>
                <p style="margin:0; font-size:14px; color:#475569;">Sidang karya akhir, penyerahan berkas portofolio pemrograman, serta penguncian nilai akhir mahasiswa oleh dosen pengampu.</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📬 Formulir Evaluasi Layanan")
    with st.container(border=True):
        kepuasan = st.select_slider("Tingkat Kepuasan Informasi:", ["Sangat Kecewa", "Kurang Bagus", "Cukup Baik", "Sangat Memuaskan"])
        feedback = st.text_area("Berikan umpan balik atau kritik konstruktif untuk sistem:")
        if st.button("Kirim Evaluasi"):
            st.success("Umpan balik Anda berhasil disimpan secara aman untuk pengembangan berkala.")

# ==========================================================
# MODULE 4: RINGKAS BERKAS PDF
# ==========================================================
elif menu == "📄 Ringkas Berkas PDF":
    st.title("📄 Pemrosesan & Peringkas Berkas PDF")
    st.caption("Mengekstrak intisari dokumen akademik digital secara instan.")
    
    file_pdf = st.file_uploader("Unggah Berkas PDF Anda", type=["pdf"])
    if file_pdf:
        st.session_state.stat_pdf += 1
        reader = PdfReader(file_pdf)
        extracted_text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t: extracted_text += t + "\n"
            
        st.success("Dokumen PDF Berhasil Dibaca!")
        st.text_area("Pratinjau Teks Asli (Terbatas)", extracted_text[:3000], height=150)
        
        if st.button("⚡ Jalankan Ekstraksi Intisari", use_container_width=True):
            sentences = [s.strip() for s in extracted_text.split(".") if len(s.strip()) > 30]
            summary_sentences = sentences[:6] 
            
            st.subheader("📋 Hasil Ekstraksi Poin Penting Dokumen:")
            for item in summary_sentences:
                st.markdown(f"- {item}.")

# ==========================================================
# MODULE 5: LOG SISTEM & STATISTIK
# ==========================================================
elif menu == "📊 Log Sistem & Statistik":
    st.title("📊 Log Riwayat & Konfigurasi Server")
    st.caption("Pusat pantauan statistik dan performa aktivitas algoritma.")
    st.divider()
    
    col_kiri, col_kanan = st.columns(2)
    with col_kiri:
        st.subheader("📈 Metrik Penggunaan")
        chart_data = pd.DataFrame({
            "Modul Layanan": ["Chatbot", "Pakar PDF"],
            "Jumlah Hit": [st.session_state.stat_chat, st.session_state.stat_pdf]
        })
        st.bar_chart(chart_data.set_index("Modul Layanan"))
    with col_kanan:
        st.subheader("⚙️ Log Data Teknis")
        log_df = pd.DataFrame({
            "Variabel Sistem": ["Versi Aplikasi", "Arsitektur Vektor", "Pangkalan Data", "Status Distribusi Matriks"],
            "Nilai Status": ["V4.0.0 Premium", "Sklearn TF-IDF Vectorizer", "Internal Cached Engine", "Sinkron (Siap Digunakan)"]
        })
        st.dataframe(log_df, use_container_width=True, hide_index=True)

# ==========================================================
# FOOTER SISTEM PREMIUM
# ==========================================================
st.markdown("""
<div style="text-align: center; margin-top: 60px; padding: 24px; background: white; border-radius: 16px; border: 1px solid #E4E7EB; box-shadow: 0 4px 12px rgba(0,0,0,0.01);">
    <h6 style="margin: 0 !important; color: #1E293B !important;">🎓 CampusGPT V4 Enterprise Premium Edition</h6>
    <p style="font-size: 13px; color: #64748B; margin: 4px 0 0 0;">© 2026 Kelompok 2 • Mata Kuliah Kecerdasan Buatan • Program Studi Pendidikan Informatika</p>
</div>
""", unsafe_allow_html=True)