---
title: "Project: AI Video Localization & Publishing Pipeline"
status: approved
---

# Project: AI Video Localization & Publishing Pipeline

## Overview

A personal project from 2026: a Python pipeline that localizes Chinese science videos into English and publishes them to YouTube, made with the original creator's permission. It replaces only the Chinese narration with an English voice, keeping the original music and sound effects.

## How the pipeline works

1. Downloads the source video and its metadata.
2. Reads the English subtitles burned into the video with OCR (RapidOCR) to build a timed script.
3. Separates the narration from the music and effects with an AI source-separation model (Demucs, which runs on PyTorch).
4. Reviews the translated script line by line: an LLM drafts improvements and a human approves every line.
5. Generates English narration with neural text-to-speech, fitting each line to its original timing.
6. Mixes the new voice over the background with ffmpeg (ducking and loudness normalisation) and encodes the video.
7. Replaces the Chinese text on the thumbnail using OCR and image inpainting (OpenCV).
8. Uploads to YouTube with English captions, chapters and the thumbnail.

## Safety and human review

Publishing goes through an MCP server. John reviewed the MCP server's source code before granting it OAuth access to his YouTube account. Every video is uploaded as private and only made public after he approves it. AI-drafted translations are reviewed line by line by a human before narration is generated.

## Tools and skills used

Python, OCR (RapidOCR), Demucs, PyTorch, neural text-to-speech, ffmpeg, OpenCV, the YouTube Data API and MCP. The pipeline includes retry logic for unreliable network connections.
