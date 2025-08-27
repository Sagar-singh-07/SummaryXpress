import yt_dlp
import os

def download_audio_from_youtube(yt_url, output_path="data/output/podcast_audio"):
    ydl_opts = {
        'format': 'bestaudio/best',
        'cookiefile': 'youtube_cookies.txt',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '320',
        }],
        'outtmpl': output_path,
        'ffmpeg_location': r'C:\Users\Sagar Kumar Singh\nlp-driven-video-summarizer-and-insight-tool\ffmpeg\bin',
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([yt_url])

    # Append .mp3 to match postprocessed file name
    full_path = output_path + ".mp3"
    print(f"✅ Audio downloaded and saved to {full_path}")
