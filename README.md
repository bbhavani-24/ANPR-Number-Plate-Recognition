# ANPR - Automatic Number Plate Recognition System

## Project Overview
A real-time computer vision system that detects and reads vehicle 
number plates from both static images and live camera feeds. 
Designed to support emergency response — when integrated with 
road cameras or dashcams, the system identifies vehicles involved 
in accidents and alerts emergency services automatically, without 
human intervention.

## Real World Problem
In accident scenarios, critical time is lost when:
- Witnesses are unavailable or in shock
- The vehicle flees the scene
- Poor visibility (night, fog, rain) makes manual identification hard

This system automates number plate detection even in low light 
and angled conditions, enabling faster emergency response.

## Features
- Real-time live camera detection
- Static image detection
- Automatic low light detection and enhancement (CLAHE + gamma)
- Perspective transform for angled number plates
- OCR-based text recognition using EasyOCR
- Automatic result logging with timestamp, lighting condition,
  and confidence score

## Tech Stack
- Python 3.9
- OpenCV — image processing, edge detection, perspective transform
- EasyOCR — optical character recognition
- NumPy — numerical operations
- Matplotlib — result visualization

## How It Works
1. Image/frame is loaded and converted to grayscale
2. System auto-detects lighting condition
3. If low light detected, CLAHE enhancement is applied
4. Canny edge detection finds sharp boundaries
5. Contour detection identifies rectangular plate regions
6. Perspective transform corrects angled plates
7. EasyOCR reads text from the corrected plate region
8. Result logged with timestamp and confidence score

## Results
Tested on 5 images and live camera (day + night conditions):

| Image    | Lighting | Plate Detected | Confidence |
|----------|----------|----------------|------------|
| car.jpg  | day      | Not detected   | -          |
| car2.jpg | day      | MPO9CUO09Z     | 0.44       |
| car3.jpg | night    | Not detected   | -          |
| car4.jpg | night    | KLG1CA2555     | 0.82       |
| car5.jpg | day      | CHO0BJO699     | 0.42       |
| Live cam | day      | Detected live  | Real-time  |
| Live cam | night    | Detected live  | Real-time  |

Key findings:
- Perspective transform improved night detection confidence by 24%
- Live camera works successfully in both day and night conditions
- Image angle and clarity impact accuracy more than lighting alone
- Low light enhancement enabled detection on images with 
  brightness as low as 23.1

## Limitations
- Struggles with heavily blurred or partially visible plates
- OCR accuracy drops on very low resolution images
- Processing speed depends on CPU (no GPU used)

## Future Scope
1. Integration with government vehicle databases for instant
   owner identification
2. Automatic SMS/API alert to emergency services with plate
   number and GPS location
3. Accident prediction using sensor fusion 
   (accelerometer + camera)
4. In-car eCall integration — vehicle detects its own accident
   and self-reports to emergency services
5. Infrared camera support for extreme low light conditions
6. Mobile app deployment for dashcam integration

## Controls (Live Mode)
- Press S — save screenshot
- Press Q — quit

## Project By
Bhavani B — Data Analytics Enthusiast  
Originally developed during Tata Technologies internship  
Enhanced with real-time detection, low light enhancement,  
and perspective transform