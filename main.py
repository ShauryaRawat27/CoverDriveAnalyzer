import cv2
import mediapipe as mp
import numpy as np
import json
import math
from typing import Dict, List, Tuple, Optional
import yt_dlp
import os

class CricketAnalyzer:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Key pose landmarks for cricket analysis
        self.key_landmarks = {
            'nose': 0,
            'left_eye': 1, 'right_eye': 2,
            'left_ear': 7, 'right_ear': 8,
            'left_shoulder': 11, 'right_shoulder': 12,
            'left_elbow': 13, 'right_elbow': 14,
            'left_wrist': 15, 'right_wrist': 16,
            'left_hip': 23, 'right_hip': 24,
            'left_knee': 25, 'right_knee': 26,
            'left_ankle': 27, 'right_ankle': 28
        }
        
        self.analysis_results = []
        self.key_frames = []
    
    def download_youtube_video(self, url: str, output_path: str = "temp_video.mp4") -> str:
        ydl_opts = {
            'format': 'best[height<=720]',
            'outtmpl': output_path,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        
        return output_path
    
    def calculate_angle(self, p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float]) -> float:
        """Calculate angle between three points - FIXED VERSION"""
        # Convert to numpy arrays
        a = np.array(p1)
        b = np.array(p2)  # vertex point
        c = np.array(p3)
        
        # Create vectors from vertex to other points
        ba = a - b
        bc = c - b
        
        # Calculate angle using dot product
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        
        # Clamp to avoid numerical errors
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        
        # Convert to degrees
        angle = np.arccos(cosine_angle) * 180.0 / np.pi
        
        return angle
    
    def calculate_distance(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def determine_batting_side(self, landmarks) -> str:
        """Determine if batsman is left or right handed based on pose"""
        # Get shoulder and hip positions
        left_shoulder = landmarks.landmark[self.key_landmarks['left_shoulder']]
        right_shoulder = landmarks.landmark[self.key_landmarks['right_shoulder']]
        left_hip = landmarks.landmark[self.key_landmarks['left_hip']]
        right_hip = landmarks.landmark[self.key_landmarks['right_hip']]
        
        # Simple heuristic: check body orientation relative to camera
        shoulder_diff = left_shoulder.x - right_shoulder.x
        
        # If left shoulder is more visible (higher x), likely right-handed stance
        return 'right' if shoulder_diff > 0 else 'left'
    
    def extract_biomechanical_metrics(self, landmarks) -> Dict:
        """Extract key biomechanical metrics from pose landmarks - IMPROVED VERSION"""
        if not landmarks:
            return {}
        
        # Get landmark positions
        def get_landmark_pos(landmark_name):
            if landmark_name in self.key_landmarks:
                landmark = landmarks.landmark[self.key_landmarks[landmark_name]]
                return (landmark.x, landmark.y)
            return None
        
        metrics = {}
        
        # Determine batting side
        batting_side = self.determine_batting_side(landmarks)
        
        # Select appropriate limbs based on batting side
        if batting_side == 'right':
            front_shoulder = get_landmark_pos('left_shoulder')
            front_elbow = get_landmark_pos('left_elbow') 
            front_wrist = get_landmark_pos('left_wrist')
            front_hip = get_landmark_pos('left_hip')
            front_knee = get_landmark_pos('left_knee')
            front_ankle = get_landmark_pos('left_ankle')
            back_shoulder = get_landmark_pos('right_shoulder')
            back_hip = get_landmark_pos('right_hip')
            back_ankle = get_landmark_pos('right_ankle')
        else:
            front_shoulder = get_landmark_pos('right_shoulder')
            front_elbow = get_landmark_pos('right_elbow')
            front_wrist = get_landmark_pos('right_wrist')
            front_hip = get_landmark_pos('right_hip')
            front_knee = get_landmark_pos('right_knee')
            front_ankle = get_landmark_pos('right_ankle')
            back_shoulder = get_landmark_pos('left_shoulder')
            back_hip = get_landmark_pos('left_hip')
            back_ankle = get_landmark_pos('left_ankle')
        
        metrics['batting_side'] = batting_side
        
        # 1. Front elbow angle (corrected)
        if front_shoulder and front_elbow and front_wrist:
            metrics['front_elbow_angle'] = self.calculate_angle(front_shoulder, front_elbow, front_wrist)
        
        # 2. Back elbow angle (for bat swing analysis)
        back_elbow = get_landmark_pos('right_elbow' if batting_side == 'right' else 'left_elbow')
        back_wrist = get_landmark_pos('right_wrist' if batting_side == 'right' else 'left_wrist')
        
        if back_shoulder and back_elbow and back_wrist:
            metrics['back_elbow_angle'] = self.calculate_angle(back_shoulder, back_elbow, back_wrist)
        
        # 3. Spine angle (improved calculation)
        left_shoulder = get_landmark_pos('left_shoulder')
        right_shoulder = get_landmark_pos('right_shoulder')
        left_hip = get_landmark_pos('left_hip')
        right_hip = get_landmark_pos('right_hip')
        
        if left_shoulder and right_shoulder and left_hip and right_hip:
            shoulder_center = ((left_shoulder[0] + right_shoulder[0]) / 2,
                             (left_shoulder[1] + right_shoulder[1]) / 2)
            hip_center = ((left_hip[0] + right_hip[0]) / 2,
                         (left_hip[1] + right_hip[1]) / 2)
            
            # Calculate spine angle from vertical (more accurate)
            spine_vector = (shoulder_center[0] - hip_center[0], shoulder_center[1] - hip_center[1])
            vertical_vector = (0, -1)  # Pointing up
            
            dot_product = spine_vector[0] * vertical_vector[0] + spine_vector[1] * vertical_vector[1]
            spine_magnitude = math.sqrt(spine_vector[0]**2 + spine_vector[1]**2)
            
            if spine_magnitude > 0:
                cos_angle = dot_product / spine_magnitude
                cos_angle = max(-1, min(1, cos_angle))  # Clamp to [-1, 1]
                metrics['spine_lean'] = math.degrees(math.acos(cos_angle))
        
        # 4. Front knee angle (corrected for cover drive)
        if front_hip and front_knee and front_ankle:
            metrics['front_knee_angle'] = self.calculate_angle(front_hip, front_knee, front_ankle)
        
        # 5. Head position (improved)
        nose = get_landmark_pos('nose')
        if nose and front_knee:
            metrics['head_knee_alignment'] = abs(nose[0] - front_knee[0])
        
        # 6. Stance width and balance
        left_ankle = get_landmark_pos('left_ankle')
        right_ankle = get_landmark_pos('right_ankle')
        
        if left_ankle and right_ankle and left_hip and right_hip:
            ankle_width = abs(left_ankle[0] - right_ankle[0])
            hip_width = abs(left_hip[0] - right_hip[0])
            metrics['stance_width'] = ankle_width
            
            # Avoid division by zero
            if ankle_width > 0.01:
                metrics['hip_ankle_ratio'] = hip_width / ankle_width
            else:
                metrics['hip_ankle_ratio'] = 1.0
        
        # 7. Weight transfer (front foot loading)
        if front_ankle and back_ankle:
            # Simple weight transfer indicator based on foot positioning
            metrics['weight_transfer'] = front_ankle[0] - back_ankle[0] if batting_side == 'right' else back_ankle[0] - front_ankle[0]
        
        return metrics
    
    def score_technique(self, metrics: Dict) -> Dict:
        """Score different aspects of the cover drive technique - CORRECTED SCORING"""
        scores = {
            'footwork': 0,
            'balance': 0,
            'bat_swing': 0,
            'head_position': 0,
            'follow_through': 0
        }
        
        comments = {
            'footwork': [],
            'balance': [],
            'bat_swing': [],
            'head_position': [],
            'follow_through': []
        }
        
        # 1. Footwork scoring (corrected ranges for knee angle)
        if 'front_knee_angle' in metrics:
            angle = metrics['front_knee_angle']
            # For cover drive, front leg should be relatively straight but with slight bend
            if 150 <= angle <= 170:  # Good range for front leg in cover drive
                scores['footwork'] = 9
                comments['footwork'].append("Excellent front foot positioning and knee angle")
            elif 140 <= angle < 150 or 170 < angle <= 180:
                scores['footwork'] = 7
                comments['footwork'].append("Good front foot positioning")
            elif 120 <= angle < 140:
                scores['footwork'] = 6
                comments['footwork'].append("Front knee too bent, affecting reach")
            else:
                scores['footwork'] = 4
                comments['footwork'].append("Poor foot positioning")
        else:
            scores['footwork'] = 5  # Default if not detected
        
        # 2. Balance scoring (corrected)
        if 'hip_ankle_ratio' in metrics and 'stance_width' in metrics:
            ratio = metrics['hip_ankle_ratio']
            width = metrics['stance_width']
            
            # Good balance: moderate stance width, proportional hip-ankle alignment
            if 0.7 <= ratio <= 1.3 and width > 0.1:
                scores['balance'] = 8
                comments['balance'].append("Excellent balance and stability")
            elif 0.5 <= ratio <= 1.5 and width > 0.05:
                scores['balance'] = 6
                comments['balance'].append("Good balance")
            else:
                scores['balance'] = 4
                comments['balance'].append("Balance needs improvement")
        else:
            scores['balance'] = 5
        
        # 3. Bat swing scoring (using both elbow angles)
        front_elbow_score = 0
        back_elbow_score = 0
        
        if 'front_elbow_angle' in metrics:
            angle = metrics['front_elbow_angle']
            # Front arm should be fairly extended in follow-through
            if 130 <= angle <= 160:
                front_elbow_score = 4
            elif 110 <= angle < 130 or 160 < angle <= 170:
                front_elbow_score = 3
            else:
                front_elbow_score = 2
        
        if 'back_elbow_angle' in metrics:
            angle = metrics['back_elbow_angle']
            # Back arm should show good extension through the shot
            if 120 <= angle <= 150:
                back_elbow_score = 4
            elif 100 <= angle < 120 or 150 < angle <= 170:
                back_elbow_score = 3
            else:
                back_elbow_score = 2
        
        scores['bat_swing'] = front_elbow_score + back_elbow_score
        if scores['bat_swing'] >= 7:
            comments['bat_swing'].append("Excellent bat swing mechanics")
        elif scores['bat_swing'] >= 5:
            comments['bat_swing'].append("Good bat swing")
        else:
            comments['bat_swing'].append("Bat swing needs refinement")
        
        # 4. Head position scoring (corrected threshold)
        if 'head_knee_alignment' in metrics:
            alignment = metrics['head_knee_alignment']
            # MediaPipe coordinates are normalized, so thresholds should be smaller
            if alignment < 0.08:  # More realistic threshold
                scores['head_position'] = 9
                comments['head_position'].append("Excellent head position and balance")
            elif alignment < 0.15:
                scores['head_position'] = 7
                comments['head_position'].append("Good head position")
            elif alignment < 0.25:
                scores['head_position'] = 5
                comments['head_position'].append("Head position acceptable")
            else:
                scores['head_position'] = 3
                comments['head_position'].append("Head position needs improvement")
        else:
            scores['head_position'] = 5
        
        # 5. Follow-through scoring (spine lean + weight transfer)
        follow_score = 0
        
        if 'spine_lean' in metrics:
            lean = metrics['spine_lean']
            # For cover drive, slight forward lean is good
            if 10 <= lean <= 25:
                follow_score += 4
                comments['follow_through'].append("Good forward lean through shot")
            elif 5 <= lean < 10 or 25 < lean <= 35:
                follow_score += 3
                comments['follow_through'].append("Acceptable body position")
            else:
                follow_score += 2
                comments['follow_through'].append("Body position could be better")
        
        if 'weight_transfer' in metrics:
            transfer = metrics['weight_transfer']
            # Positive value indicates good weight transfer to front foot
            if transfer > 0.05:
                follow_score += 4
                comments['follow_through'].append("Good weight transfer to front foot")
            elif transfer > 0:
                follow_score += 3
            else:
                follow_score += 2
                comments['follow_through'].append("Limited weight transfer")
        
        scores['follow_through'] = min(follow_score, 10)
        
        return {'scores': scores, 'comments': comments}
    
    def analyze_frame(self, frame, frame_number: int) -> Dict:
        """Analyze a single frame"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        frame_data = {
            'frame_number': frame_number,
            'pose_detected': False,
            'metrics': {},
            'scores': {},
            'annotated_frame': frame.copy()
        }
        
        if results.pose_landmarks:
            frame_data['pose_detected'] = True
            
            # Extract biomechanical metrics
            frame_data['metrics'] = self.extract_biomechanical_metrics(results.pose_landmarks)
            
            # Score the technique
            scoring_result = self.score_technique(frame_data['metrics'])
            frame_data['scores'] = scoring_result['scores']
            frame_data['comments'] = scoring_result['comments']
            
            # Draw pose landmarks
            self.mp_drawing.draw_landmarks(
                frame_data['annotated_frame'],
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
            )
            
            # Add metric annotations
            self.add_metric_annotations(frame_data['annotated_frame'], frame_data['metrics'], frame_data['scores'])
        
        return frame_data
    
    def add_metric_annotations(self, frame, metrics: Dict, scores: Dict):
        """Add metric and score annotations to frame"""
        y_offset = 30
        
        # Add batting side info
        if 'batting_side' in metrics:
            text = f"Batting Side: {metrics['batting_side'].title()}-handed"
            cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            y_offset += 25
        
        # Add key metrics
        key_metrics = ['front_elbow_angle', 'front_knee_angle', 'spine_lean', 'head_knee_alignment']
        for metric in key_metrics:
            if metric in metrics:
                value = metrics[metric]
                if isinstance(value, float):
                    text = f"{metric.replace('_', ' ').title()}: {value:.1f}"
                    cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    y_offset += 20
        
        # Add scores
        y_offset += 10
        cv2.putText(frame, "TECHNIQUE SCORES:", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        y_offset += 25
        
        for aspect, score in scores.items():
            text = f"{aspect.replace('_', ' ').title()}: {score}/10"
            color = (0, 255, 0) if score >= 7 else (0, 165, 255) if score >= 5 else (0, 0, 255)
            cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 20
    
    def analyze_video(self, video_path: str, start_time: int = 0, duration: int = 10) -> Dict:
        """Analyze video for cover drive technique"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Set start position
        start_frame = start_time * fps
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Calculate frames to analyze
        end_frame = min(start_frame + (duration * fps), total_frames)
        frames_to_analyze = end_frame - start_frame
        
        print(f"Analyzing {frames_to_analyze} frames from {start_time}s to {start_time + duration}s")
        
        frame_analyses = []
        frame_count = 0
        
        while cap.isOpened() and frame_count < frames_to_analyze:
            ret, frame = cap.read()
            if not ret:
                break
            
            current_frame = start_frame + frame_count
            frame_analysis = self.analyze_frame(frame, current_frame)
            frame_analyses.append(frame_analysis)
            
            # Store key frames (every 10th frame or frames with good pose detection)
            if frame_count % (fps // 3) == 0 or (frame_analysis['pose_detected'] and len(self.key_frames) < 5):
                self.key_frames.append(frame_analysis)
            
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{frames_to_analyze} frames")
        
        cap.release()
        
        # Generate overall analysis
        overall_analysis = self.generate_overall_analysis(frame_analyses)
        
        return {
            'video_path': video_path,
            'analysis_period': {'start': start_time, 'duration': duration},
            'total_frames_analyzed': len(frame_analyses),
            'overall_analysis': overall_analysis,
            'key_frames': len(self.key_frames),
            'detailed_frames': frame_analyses
        }
    
    def generate_overall_analysis(self, frame_analyses: List[Dict]) -> Dict:
        """Generate overall analysis from all frames"""
        valid_analyses = [fa for fa in frame_analyses if fa['pose_detected']]
        
        if not valid_analyses:
            return {'error': 'No valid pose detections found'}
        
        # Calculate average metrics
        avg_metrics = {}
        metric_keys = set()
        for analysis in valid_analyses:
            metric_keys.update(analysis['metrics'].keys())
        
        for key in metric_keys:
            values = [a['metrics'][key] for a in valid_analyses if key in a['metrics'] and isinstance(a['metrics'][key], (int, float))]
            if values:
                avg_metrics[key] = sum(values) / len(values)
        
        # Calculate average scores
        avg_scores = {}
        score_keys = set()
        for analysis in valid_analyses:
            if 'scores' in analysis:
                score_keys.update(analysis['scores'].keys())
        
        for key in score_keys:
            values = [a['scores'][key] for a in valid_analyses if 'scores' in a and key in a['scores']]
            if values:
                avg_scores[key] = sum(values) / len(values)
        
        # Overall technique score
        overall_score = sum(avg_scores.values()) / len(avg_scores) if avg_scores else 0
        
        return {
            'frames_with_pose': len(valid_analyses),
            'pose_detection_rate': len(valid_analyses) / len(frame_analyses),
            'average_metrics': avg_metrics,
            'average_scores': avg_scores,
            'overall_technique_score': round(overall_score, 1),
            'grade': self.get_technique_grade(overall_score)
        }
    
    def get_technique_grade(self, score: float) -> str:
        """Convert numerical score to letter grade"""
        if score >= 8:
            return 'A+ (Excellent)'
        elif score >= 7:
            return 'A (Very Good)'
        elif score >= 6:
            return 'B (Good)'
        elif score >= 5:
            return 'C (Average)'
        else:
            return 'D (Needs Improvement)'
    
    def save_key_frames(self, output_dir: str = "key_frames"):
        """Save annotated key frames"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        for i, frame_data in enumerate(self.key_frames[:5]):
            filename = f"{output_dir}/key_frame_{i+1}_frame_{frame_data['frame_number']}.jpg"
            cv2.imwrite(filename, frame_data['annotated_frame'])
            print(f"Saved key frame: {filename}")
    
    def save_analysis_report(self, analysis_result: Dict, output_file: str = "analysis_report.json"):
        """Save detailed analysis report"""
        # Remove annotated frames from the detailed analysis to reduce file size
        simplified_result = analysis_result.copy()
        if 'detailed_frames' in simplified_result:
            for frame in simplified_result['detailed_frames']:
                if 'annotated_frame' in frame:
                    del frame['annotated_frame']
        
        with open(output_file, 'w') as f:
            json.dump(simplified_result, f, indent=2)
        
        print(f"Analysis report saved: {output_file}")

def main():
    # Example usage
    analyzer = CricketAnalyzer()
    
    # Option 1: Analyze YouTube video
    youtube_url = input("Enter YouTube URL (or press Enter to skip): ").strip()
    
    if youtube_url:
        try:
            print("Downloading video...")
            video_path = analyzer.download_youtube_video(youtube_url)
            print(f"Video downloaded: {video_path}")
        except Exception as e:
            print(f"Error downloading video: {e}")
            return
    else:
        # Option 2: Use local video file
        video_path = input("Enter path to local video file: ").strip()
        if not os.path.exists(video_path):
            print("Video file not found!")
            return
    
    # Get analysis parameters
    try:
        start_time = int(input("Start time (seconds, default 0): ") or "0")
        duration = int(input("Duration (seconds, default 10): ") or "10")
    except ValueError:
        start_time, duration = 0, 10
    
    print("\nStarting analysis...")
    
    try:
        # Analyze the video
        results = analyzer.analyze_video(video_path, start_time, duration)
        
        # Save results
        analyzer.save_analysis_report(results)
        analyzer.save_key_frames()
        
        # Print summary
        print("\n" + "="*50)
        print("CRICKET COVER DRIVE ANALYSIS SUMMARY")
        print("="*50)
        
        overall = results['overall_analysis']
        print(f"Overall Technique Score: {overall['overall_technique_score']}/10")
        print(f"Grade: {overall['grade']}")
        print(f"Pose Detection Rate: {overall['pose_detection_rate']:.1%}")
        
        print("\nIndividual Aspect Scores:")
        for aspect, score in overall['average_scores'].items():
            print(f"  {aspect.replace('_', ' ').title()}: {score:.1f}/10")
        
        print(f"\nKey biomechanical metrics:")
        for metric, value in overall['average_metrics'].items():
            if isinstance(value, (int, float)):
                print(f"  {metric.replace('_', ' ').title()}: {value:.1f}")
            else:
                print(f"  {metric.replace('_', ' ').title()}: {value}")
        
        print(f"\nFiles generated:")
        print(f"  - analysis_report.json (detailed analysis)")
        print(f"  - key_frames/ directory (annotated frames)")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
    
    finally:
        # Cleanup
        if youtube_url and os.path.exists("temp_video.mp4"):
            os.remove("temp_video.mp4")
            print("Cleaned up temporary files")

if __name__ == "__main__":
    main()