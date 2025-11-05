import React, { useState, useRef, useEffect } from 'react';
import { StyleSheet, View, Text, Alert, Platform } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { Camera, CameraType, CameraView } from 'expo-camera';
import ROIOverlay from './components/ROIOverlay';
import CaptureControls from './components/CaptureControls';
import { verifyOne, identifyTop1, checkHealth, VerifyOneResponse, IdentifyTop1Response } from './lib/api';
import { calculateROI, computeFrameDifference } from './lib/image';

type CaptureStep = 'first' | 'second' | 'complete';

export default function App() {
  const [hasPermission, setHasPermission] = useState<boolean | null>(null);
  const [captureStep, setCaptureStep] = useState<CaptureStep>('first');
  const [frame1Uri, setFrame1Uri] = useState<string | null>(null);
  const [frame2Uri, setFrame2Uri] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<VerifyOneResponse | IdentifyTop1Response | null>(null);
  const [serverStatus, setServerStatus] = useState<string>('Unknown');
  
  const cameraRef = useRef<CameraView>(null);

  useEffect(() => {
    (async () => {
      const { status } = await Camera.requestCameraPermissionsAsync();
      setHasPermission(status === 'granted');
      
      // Test server connection on startup
      testConnection();
    })();
  }, []);

  const testConnection = async () => {
    try {
      console.log('🔍 Testing server connection...');
      const health = await checkHealth();
      console.log('✅ Server health:', health);
      setServerStatus(`✅ Connected (${health.num_templates} subjects)`);
      Alert.alert(
        'Server Connected',
        `Status: ${health.status}\nTemplates: ${health.num_templates}\nThreshold: ${health.threshold.toFixed(4)}`
      );
    } catch (error: any) {
      console.error('❌ Connection test failed:', error);
      setServerStatus('❌ Connection Failed');
      Alert.alert(
        'Connection Error',
        'Cannot reach server at http://10.215.221.181:8000\n\nMake sure:\n1. Backend server is running\n2. You are on the same WiFi network\n3. Firewall allows connection',
        [{ text: 'OK' }]
      );
    }
  };

  const handleCapture = async () => {
    if (!cameraRef.current) {
      Alert.alert('Error', 'Camera not ready');
      return;
    }

    try {
      // Capture photo
      const photo = await cameraRef.current.takePictureAsync({
        quality: 0.8,
        skipProcessing: true,
      });

      if (!photo || !photo.uri) {
        Alert.alert('Error', 'Failed to capture image');
        return;
      }

      if (captureStep === 'first') {
        // First frame captured
        setFrame1Uri(photo.uri);
        setCaptureStep('second');
        
        Alert.alert(
          'Frame 1 Captured',
          'Now slightly open or close your mouth and capture again for liveness detection.',
          [{ text: 'OK' }]
        );
      } else if (captureStep === 'second') {
        // Second frame captured - perform liveness check
        setFrame2Uri(photo.uri);
        
        if (!frame1Uri) {
          Alert.alert('Error', 'First frame missing');
          return;
        }

        // Compute frame difference for basic liveness detection
        const difference = await computeFrameDifference(frame1Uri, photo.uri);
        
        console.log('Frame difference:', difference);
        
        // Threshold for liveness: if difference < 0.02, frames are too similar
        if (difference < 0.02) {
          Alert.alert(
            'Liveness Check Failed',
            'The two frames are too similar. Please try again with more movement (slightly open/close mouth).',
            [
              {
                text: 'Retry',
                onPress: () => {
                  setFrame1Uri(null);
                  setFrame2Uri(null);
                  setCaptureStep('first');
                },
              },
            ]
          );
          return;
        }

        // Liveness passed
        setCaptureStep('complete');
        Alert.alert(
          'Capture Complete',
          'Liveness check passed! Choose verification mode below.',
          [{ text: 'OK' }]
        );
      }
    } catch (error) {
      console.error('Capture error:', error);
      Alert.alert('Error', 'Failed to capture image');
    }
  };

  const handleVerify = async (subjectId: string) => {
    if (!frame2Uri) {
      Alert.alert('Error', 'No captured image available');
      return;
    }

    setLoading(true);
    setResult(null);

    try {
      // Use the second frame (most recent) for verification
      const response = await verifyOne(frame2Uri, subjectId);
      setResult(response);
    } catch (error: any) {
      console.error('Verification error:', error);
      
      let errorMessage = 'Failed to verify. Please check server connection.';
      if (error.response) {
        errorMessage = error.response.data?.detail || errorMessage;
      }
      
      Alert.alert('Verification Error', errorMessage);
    } finally {
      setLoading(false);
    }
  };

  const handleIdentify = async () => {
    if (!frame2Uri) {
      Alert.alert('Error', 'No captured image available');
      return;
    }

    setLoading(true);
    setResult(null);

    try {
      // Use the second frame (most recent) for identification
      const response = await identifyTop1(frame2Uri);
      setResult(response);
    } catch (error: any) {
      console.error('Identification error:', error);
      
      let errorMessage = 'Failed to identify. Please check server connection.';
      if (error.response) {
        errorMessage = error.response.data?.detail || errorMessage;
      }
      
      Alert.alert('Identification Error', errorMessage);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    // Reset all state to start over
    setCaptureStep('first');
    setFrame1Uri(null);
    setFrame2Uri(null);
    setResult(null);
    setLoading(false);
  };

  if (hasPermission === null) {
    return (
      <View style={styles.container}>
        <Text style={styles.message}>Requesting camera permission...</Text>
      </View>
    );
  }

  if (hasPermission === false) {
    return (
      <View style={styles.container}>
        <Text style={styles.message}>
          Camera access denied. Please enable camera permissions in your device settings.
        </Text>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <StatusBar style="light" />
      
      {/* Camera View */}
      <View style={styles.cameraContainer}>
        <CameraView
          style={styles.camera}
          facing="front"
          ref={cameraRef}
        >
          {/* ROI Overlay */}
          <ROIOverlay visible={captureStep !== 'complete'} />
          
          {/* Server Status */}
          <View style={styles.statusOverlay}>
            <Text style={styles.statusText}>{serverStatus}</Text>
          </View>
          
          {/* Instructions overlay */}
          {captureStep !== 'complete' && (
            <View style={styles.instructionOverlay}>
              <Text style={styles.instructionText}>
                {captureStep === 'first'
                  ? 'Position your teeth within the frame'
                  : 'Slightly open or close your mouth'}
              </Text>
            </View>
          )}
        </CameraView>
      </View>

      {/* Controls */}
      <View style={styles.controlsContainer}>
        <CaptureControls
          onCapture={handleCapture}
          onVerify={handleVerify}
          onIdentify={handleIdentify}
          onReset={handleReset}
          loading={loading}
          result={result}
          captureStep={captureStep}
        />
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000',
  },
  cameraContainer: {
    flex: 1,
    overflow: 'hidden',
  },
  camera: {
    flex: 1,
  },
  statusOverlay: {
    position: 'absolute',
    top: 30,
    left: 10,
    right: 10,
    backgroundColor: 'rgba(0, 0, 0, 0.6)',
    padding: 8,
    borderRadius: 8,
  },
  statusText: {
    fontSize: 12,
    color: '#FFFFFF',
    textAlign: 'center',
    fontWeight: '600',
  },
  instructionOverlay: {
    position: 'absolute',
    top: 60,
    left: 0,
    right: 0,
    alignItems: 'center',
    paddingHorizontal: 20,
  },
  instructionText: {
    fontSize: 18,
    color: '#FFFFFF',
    textAlign: 'center',
    backgroundColor: 'rgba(0, 0, 0, 0.7)',
    paddingVertical: 12,
    paddingHorizontal: 24,
    borderRadius: 8,
    fontWeight: '600',
    overflow: 'hidden',
  },
  controlsContainer: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
  },
  message: {
    fontSize: 16,
    color: '#FFF',
    textAlign: 'center',
    padding: 20,
  },
});
