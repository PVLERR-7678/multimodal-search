import json
import os
import tempfile
import zipfile
import faiss
import librosa
import numpy as np
import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from pinecone import Pinecone
from transformers import CLIPModel, CLIPProcessor, pipeline

PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
INDEX_NAME = "multimodal"

CLIP_MODEL = "openai/clip-vit-base-patch32"
WHISPER_MODEL = "openai/whisper-tiny"
SAMPLE_RATE = 16_000

IVF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ivf")
RECEIPT_DIR = os.path.join(IVF_DIR, "receipts")
NPROBE = 8
MODALITIES = ["text", "image", "audio", "video"]

IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]
AUDIO_TYPES = ["wav", "mp3", "m4a", "flac", "ogg"]

MINDS_REPO = "PolyAI/minds14"
MINDS_FILE = "en-US/train-00000-of-00001.parquet"
VIDEO_REPO = "Intel/Video_Summarization_For_Retail"
VIDEO_ZIP = "VideoSumForRetailData.zip"

HIDE_TOOLBAR = """<style>
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stStatusWidget"] {display: none;}
</style>"""


@st.cache_resource(show_spinner="Loading CLIP...")
def load_clip():
    return CLIPModel.from_pretrained(CLIP_MODEL).eval(), CLIPProcessor.from_pretrained(CLIP_MODEL)


@st.cache_resource(show_spinner="Loading Whisper...")
def load_transcriber():
    return pipeline("automatic-speech-recognition", model=WHISPER_MODEL)


@st.cache_resource
def connect_pinecone():
    return Pinecone(api_key=PINECONE_API_KEY).Index(INDEX_NAME)


@st.cache_resource(show_spinner="Loading IVF indexes...")
def load_ivf_indexes():
    indexes, ids = {}, {}
    for modality in MODALITIES:
        index_path = os.path.join(IVF_DIR, f"{modality}.index")
        if not os.path.exists(index_path):
            continue
        indexes[modality] = faiss.read_index(index_path)
        indexes[modality].nprobe = min(NPROBE, indexes[modality].nlist)
        with open(os.path.join(IVF_DIR, f"{modality}_ids.json")) as f:
            ids[modality] = json.load(f)
    return indexes, ids


def normalize(features):
    if not torch.is_tensor(features):
        features = features.pooler_output
    features = features / features.norm(dim=-1, keepdim=True)
    return features.numpy().astype(np.float32)


@torch.no_grad()
def embed_text(texts):
    model, processor = load_clip()
    inputs = processor(text=list(texts), return_tensors="pt", padding=True, truncation=True)
    return normalize(model.get_text_features(**inputs))


@torch.no_grad()
def embed_images(images):
    model, processor = load_clip()
    inputs = processor(images=list(images), return_tensors="pt")
    return normalize(model.get_image_features(**inputs))


def transcribe(waveform):
    return load_transcriber()({"raw": waveform, "sampling_rate": SAMPLE_RATE})["text"].strip()


def load_audio(data, suffix, max_seconds=None):
    with tempfile.NamedTemporaryFile(suffix=suffix) as temp_file:
        temp_file.write(data)
        temp_file.flush()
        waveform, _ = librosa.load(temp_file.name, sr=SAMPLE_RATE, duration=max_seconds)
    return waveform


@st.cache_resource(show_spinner="Downloading MINDS-14 audio...")
def load_minds_recordings():
    table = pd.read_parquet(hf_hub_download(MINDS_REPO, MINDS_FILE, repo_type="dataset"), columns=["path", "audio"])
    return {path: audio["bytes"] for path, audio in zip(table["path"], table["audio"])}


@st.cache_resource(show_spinner="Downloading retail videos...")
def find_video_folder():
    target = os.path.join(tempfile.gettempdir(), "retail_videos")
    if not os.path.isdir(target):
        with zipfile.ZipFile(hf_hub_download(VIDEO_REPO, VIDEO_ZIP, repo_type="dataset")) as archive:
            archive.extractall(target)
    for folder, _, filenames in os.walk(target):
        if "clips_anno.json" in filenames:
            return os.path.join(folder, "clips")
    return target


def search(query_vector, modality, k):
    indexes, ids = load_ivf_indexes()
    scores, positions = indexes[modality].search(query_vector.reshape(1, -1), k)

    matches = []
    for position, score in zip(positions[0], scores[0]):
        if position >= 0:
            matches.append((ids[modality][position], float(score)))
    if not matches:
        return pd.DataFrame()

    records = connect_pinecone().fetch(ids=[vector_id for vector_id, _ in matches]).vectors
    rows = []
    for vector_id, score in matches:
        metadata = records[vector_id].metadata if vector_id in records else {}
        rows.append({
            "score": round(score, 3),
            "content": metadata.get("text") or metadata.get("description") or ", ".join(metadata.get("items", [])),
            "file": metadata.get("file", ""),
            "start_s": metadata.get("start_s"),
            "end_s": metadata.get("end_s"),
            "category": metadata.get("category") or metadata.get("intent", ""),
            "thumbnail": metadata.get("thumbnail", ""),
        })
    return pd.DataFrame(rows)


def show_text_file(result, key):
    lines = [result["content"]]
    for field in ("category", "file"):
        if result[field]:
            lines.append(f"{field}: {result[field]}")
    st.download_button("Download", "\n".join(lines), file_name="text_result.txt", key=key)


def show_receipt_file(result, key):
    path = os.path.join(RECEIPT_DIR, result["thumbnail"])
    if not result["thumbnail"] or not os.path.exists(path):
        st.caption("Receipt image not available.")
        return
    st.image(path, width=300)
    with open(path, "rb") as f:
        st.download_button("Download", f.read(), file_name=result["thumbnail"], key=key)


def show_audio_file(result, key):
    recording = load_minds_recordings().get(result["file"])
    if recording:
        st.audio(recording, format="audio/wav")
        st.download_button("Download", recording, file_name=os.path.basename(result["file"]), key=key)


def show_video_file(result, key):
    path = os.path.join(find_video_folder(), result["file"])
    if os.path.exists(path):
        st.video(path, start_time=int(result["start_s"] or 0))
        with open(path, "rb") as f:
            st.download_button("Download", f.read(), file_name=result["file"], key=key)


SHOW_FILE = {"text": show_text_file, "image": show_receipt_file, "audio": show_audio_file, "video": show_video_file}


def show_results(query_vector, modalities, k, tab):
    for modality in modalities:
        st.subheader(modality.capitalize())
        results = search(query_vector, modality, k)
        if results.empty:
            st.caption("No results.")
            continue
        st.dataframe(results.drop(columns="thumbnail"), hide_index=True, key=f"{tab}-table-{modality}")
        if st.toggle("Show files", key=f"{tab}-files-{modality}"):
            for rank, result in results.iterrows():
                st.caption(f"#{rank + 1}  score {result['score']}  {result['file'] or result['content']}")
                SHOW_FILE[modality](result, key=f"{tab}-download-{modality}-{rank}")


def show_sidebar():
    with st.sidebar:
        k = st.slider("Results per media type (top-K)", min_value=1, max_value=20, value=5)
        selected = st.multiselect("Media types", MODALITIES, default=MODALITIES)
    return k, selected


def text_search_tab(modalities, k):
    phrase = st.text_input("Describe what you're looking for")
    if phrase:
        show_results(embed_text([phrase])[0], modalities, k, "text-query")


def image_search_tab(modalities, k):
    image_file = st.file_uploader("Search with an image", type=IMAGE_TYPES, key="image_query")
    if image_file:
        image = Image.open(image_file).convert("RGB")
        st.image(image, width=250)
        show_results(embed_images([image])[0], modalities, k, "image-query")


def audio_search_tab(modalities, k):
    audio_file = st.file_uploader("Search with an audio clip", type=AUDIO_TYPES, key="audio_query")
    if audio_file:
        st.audio(audio_file)
        suffix = os.path.splitext(audio_file.name)[1].lower()
        transcript = transcribe(load_audio(audio_file.getvalue(), suffix, max_seconds=30))
        st.write(f"Transcript: *{transcript or '(no speech detected)'}*")
        if transcript:
            show_results(embed_text([transcript])[0], modalities, k, "audio-query")


def main():
    st.set_page_config(page_title="Multimodal Search", layout="wide")
    st.markdown(HIDE_TOOLBAR, unsafe_allow_html=True)
    st.title("Multimodal Semantic Search")

    k, selected = show_sidebar()
    indexes, _ = load_ivf_indexes()
    if not indexes:
        st.error("No IVF indexes found in ivf/. Run final.ipynb and copy its ivf/ output folder into the repo.")
        st.stop()

    modalities = [modality for modality in selected if modality in indexes]
    text_tab, image_tab, audio_tab = st.tabs(["Text search", "Image search", "Audio search"])
    with text_tab:
        text_search_tab(modalities, k)
    with image_tab:
        image_search_tab(modalities, k)
    with audio_tab:
        audio_search_tab(modalities, k)


if __name__ == "__main__":
    main()
