import axios from 'axios';
import { Platform } from 'react-native';

// Update this to your server IP address
// For iOS simulator: http://localhost:8000
// For Android emulator: http://10.0.2.2:8000
// For physical device: http://YOUR_COMPUTER_IP:8000

// Auto-detect based on platform
const getApiUrl = () => {
  // For Expo Go on physical device, always use network IP
  return 'http://10.215.221.181:8000';
  
  // Uncomment below for emulator/simulator testing:
  // if (Platform.OS === 'android') {
  //   return 'http://10.0.2.2:8000'; // Android emulator
  // } else {
  //   return 'http://localhost:8000'; // iOS simulator
  // }
};

const API_BASE_URL = getApiUrl();

console.log('🔗 API URL:', API_BASE_URL);

export interface VerifyOneResponse {
  subject_id: string;
  score: number;
  threshold: number;
  accept: boolean;
  message: string;
}

export interface IdentifyTop1Response {
  best_subject_id: string;
  score: number;
  threshold: number;
  accept: boolean;
  message: string;
  top_matches: { [key: string]: number };
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  templates_loaded: boolean;
  num_templates: number;
  threshold: number;
  device: string;
}

/**
 * Verify image against a specific enrolled subject (1:1 verification)
 */
export async function verifyOne(
  imageUri: string,
  subjectId: string
): Promise<VerifyOneResponse> {
  console.log('📤 Verifying with subject:', subjectId);
  console.log('📤 API URL:', API_BASE_URL);
  
  const formData = new FormData();
  
  // @ts-ignore - React Native FormData handles file URIs
  formData.append('image', {
    uri: imageUri,
    type: 'image/jpeg',
    name: 'teeth.jpg',
  });
  formData.append('subject_id', subjectId);

  try {
    const response = await axios.post<VerifyOneResponse>(
      `${API_BASE_URL}/verify_one`,
      formData,
      {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        timeout: 30000,
      }
    );
    console.log('✅ Verify response:', response.data);
    return response.data;
  } catch (error: any) {
    console.error('❌ Verify error:', error.message);
    if (error.response) {
      console.error('❌ Response data:', error.response.data);
      console.error('❌ Response status:', error.response.status);
    } else if (error.request) {
      console.error('❌ No response received. Check network connection.');
      console.error('❌ Request:', error.request);
    }
    throw error;
  }
}

/**
 * Identify the best matching subject from enrollment database (1:N identification)
 */
export async function identifyTop1(
  imageUri: string
): Promise<IdentifyTop1Response> {
  console.log('📤 Identifying from image');
  console.log('📤 API URL:', API_BASE_URL);
  
  const formData = new FormData();
  
  // @ts-ignore - React Native FormData handles file URIs
  formData.append('image', {
    uri: imageUri,
    type: 'image/jpeg',
    name: 'teeth.jpg',
  });

  try {
    const response = await axios.post<IdentifyTop1Response>(
      `${API_BASE_URL}/identify_top1`,
      formData,
      {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        timeout: 30000,
      }
    );
    console.log('✅ Identify response:', response.data);
    return response.data;
  } catch (error: any) {
    console.error('❌ Identify error:', error.message);
    if (error.response) {
      console.error('❌ Response data:', error.response.data);
      console.error('❌ Response status:', error.response.status);
    } else if (error.request) {
      console.error('❌ No response received. Check network connection.');
      console.error('❌ Request:', error.request);
    }
    throw error;
  }
}

/**
 * Check server health
 */
export async function checkHealth(): Promise<HealthResponse> {
  const response = await axios.get<HealthResponse>(
    `${API_BASE_URL}/health`,
    { timeout: 5000 }
  );
  return response.data;
}

/**
 * Update API base URL (useful for configuration)
 */
export function setApiBaseUrl(url: string): void {
  // This is a simplified version - in production, use a state management solution
  console.warn('API URL changed to:', url);
}
