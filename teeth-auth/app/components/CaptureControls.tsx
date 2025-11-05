import React from 'react';
import {
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
  TextInput,
  Alert,
} from 'react-native';
import { VerifyOneResponse, IdentifyTop1Response } from '../lib/api';
import { formatScore, getScoreColor } from '../lib/image';

interface CaptureControlsProps {
  onCapture: () => void;
  onVerify: (subjectId: string) => void;
  onIdentify: () => void;
  onReset?: () => void;
  loading: boolean;
  result: VerifyOneResponse | IdentifyTop1Response | null;
  captureStep: 'first' | 'second' | 'complete';
}

/**
 * Control buttons and result display for teeth capture and verification
 */
export default function CaptureControls({
  onCapture,
  onVerify,
  onIdentify,
  onReset,
  loading,
  result,
  captureStep,
}: CaptureControlsProps) {
  const [subjectId, setSubjectId] = React.useState('');
  const [mode, setMode] = React.useState<'verify' | 'identify'>('identify');

  const handleCapture = () => {
    onCapture();
  };

  const handleVerify = () => {
    if (subjectId.trim().length === 0) {
      Alert.alert('Error', 'Please enter a Subject ID');
      return;
    }
    onVerify(subjectId);
  };

  const handleIdentify = () => {
    onIdentify();
  };

  const handleReset = () => {
    if (onReset) {
      onReset();
    }
  };

  const renderInstructions = () => {
    if (captureStep === 'first') {
      return (
        <Text style={styles.instruction}>
          Position your teeth in the frame and capture
        </Text>
      );
    } else if (captureStep === 'second') {
      return (
        <Text style={styles.instruction}>
          Slightly open or close your mouth, then capture again
        </Text>
      );
    }
    return null;
  };

  const renderResult = () => {
    if (!result) return null;

    const isVerifyResult = 'subject_id' in result;
    const scoreColor = getScoreColor(result.score, result.threshold);

    return (
      <View style={styles.resultContainer}>
        <View style={styles.resultHeader}>
          <Text style={styles.resultTitle}>
            {result.accept ? '✓ Verified' : '✗ Rejected'}
          </Text>
        </View>

        {isVerifyResult ? (
          <Text style={styles.resultSubject}>
            Subject: {(result as VerifyOneResponse).subject_id}
          </Text>
        ) : (
          <>
            <Text style={styles.resultSubject}>
              Best Match: {(result as IdentifyTop1Response).best_subject_id}
            </Text>
            {(result as IdentifyTop1Response).top_matches && (
              <View style={styles.topMatches}>
                <Text style={styles.topMatchesTitle}>Top Matches:</Text>
                {Object.entries((result as IdentifyTop1Response).top_matches)
                  .slice(0, 3)
                  .map(([id, score]) => (
                    <Text key={id} style={styles.topMatchItem}>
                      {id}: {formatScore(score as number)}%
                    </Text>
                  ))}
              </View>
            )}
          </>
        )}

        <View style={styles.scoreContainer}>
          <View style={styles.scoreRow}>
            <Text style={styles.scoreLabel}>Score:</Text>
            <Text style={[styles.scoreValue, { color: scoreColor }]}>
              {formatScore(result.score)}%
            </Text>
          </View>
          <View style={styles.scoreRow}>
            <Text style={styles.scoreLabel}>Threshold:</Text>
            <Text style={styles.scoreValue}>
              {formatScore(result.threshold)}%
            </Text>
          </View>
        </View>

        <Text style={styles.resultMessage}>{result.message}</Text>
      </View>
    );
  };

  return (
    <View style={styles.container}>
      {renderInstructions()}

      {/* Capture button */}
      {captureStep !== 'complete' && (
        <TouchableOpacity
          style={[styles.button, styles.captureButton]}
          onPress={handleCapture}
          disabled={loading}
        >
          <Text style={styles.buttonText}>
            {captureStep === 'first' ? 'Capture Frame 1' : 'Capture Frame 2'}
          </Text>
        </TouchableOpacity>
      )}

      {/* Mode selection */}
      {captureStep === 'complete' && !loading && !result && (
        <>
          <View style={styles.modeSelector}>
            <TouchableOpacity
              style={[
                styles.modeButton,
                mode === 'verify' && styles.modeButtonActive,
              ]}
              onPress={() => setMode('verify')}
            >
              <Text
                style={[
                  styles.modeButtonText,
                  mode === 'verify' && styles.modeButtonTextActive,
                ]}
              >
                1:1 Verify
              </Text>
            </TouchableOpacity>
            <TouchableOpacity
              style={[
                styles.modeButton,
                mode === 'identify' && styles.modeButtonActive,
              ]}
              onPress={() => setMode('identify')}
            >
              <Text
                style={[
                  styles.modeButtonText,
                  mode === 'identify' && styles.modeButtonTextActive,
                ]}
              >
                1:N Identify
              </Text>
            </TouchableOpacity>
          </View>

          {mode === 'verify' ? (
            <>
              <TextInput
                style={styles.input}
                placeholder="Enter Subject ID"
                placeholderTextColor="#999"
                value={subjectId}
                onChangeText={setSubjectId}
                autoCapitalize="none"
                autoCorrect={false}
              />
              <TouchableOpacity
                style={[styles.button, styles.verifyButton]}
                onPress={handleVerify}
              >
                <Text style={styles.buttonText}>Verify Identity</Text>
              </TouchableOpacity>
            </>
          ) : (
            <TouchableOpacity
              style={[styles.button, styles.identifyButton]}
              onPress={handleIdentify}
            >
              <Text style={styles.buttonText}>Identify</Text>
            </TouchableOpacity>
          )}
        </>
      )}

      {/* Loading indicator */}
      {loading && (
        <View style={styles.loadingContainer}>
          <ActivityIndicator size="large" color="#2196F3" style={{ marginBottom: 12 }} />
          <Text style={styles.loadingText}>Processing...</Text>
        </View>
      )}

      {/* Result display */}
      {renderResult()}

      {/* Reset button */}
      {(result || captureStep === 'complete') && !loading && (
        <TouchableOpacity
          style={[styles.button, styles.resetButton]}
          onPress={handleReset}
        >
          <Text style={styles.buttonText}>Capture New</Text>
        </TouchableOpacity>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    padding: 20,
    backgroundColor: 'rgba(0, 0, 0, 0.8)',
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
  },
  instruction: {
    fontSize: 16,
    color: '#FFF',
    textAlign: 'center',
    marginBottom: 16,
    fontWeight: '500',
  },
  button: {
    paddingVertical: 16,
    paddingHorizontal: 24,
    borderRadius: 12,
    alignItems: 'center',
    marginVertical: 8,
  },
  captureButton: {
    backgroundColor: '#2196F3',
  },
  verifyButton: {
    backgroundColor: '#4CAF50',
  },
  identifyButton: {
    backgroundColor: '#9C27B0',
  },
  resetButton: {
    backgroundColor: '#757575',
  },
  buttonText: {
    color: '#FFFFFF',
    fontSize: 16,
    fontWeight: '600',
  },
  modeSelector: {
    flexDirection: 'row',
    marginBottom: 16,
    borderRadius: 8,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: '#444',
  },
  modeButton: {
    flex: 1,
    paddingVertical: 12,
    backgroundColor: '#222',
    alignItems: 'center',
  },
  modeButtonActive: {
    backgroundColor: '#2196F3',
  },
  modeButtonText: {
    color: '#999',
    fontSize: 14,
    fontWeight: '600',
  },
  modeButtonTextActive: {
    color: '#FFF',
  },
  input: {
    backgroundColor: '#333',
    color: '#FFF',
    paddingVertical: 14,
    paddingHorizontal: 16,
    borderRadius: 8,
    fontSize: 16,
    marginBottom: 12,
    borderWidth: 1,
    borderColor: '#555',
  },
  loadingContainer: {
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 24,
    minHeight: 100,
  },
  loadingText: {
    color: '#FFF',
    marginTop: 12,
    fontSize: 16,
  },
  resultContainer: {
    backgroundColor: '#1E1E1E',
    borderRadius: 12,
    padding: 20,
    marginVertical: 16,
    borderWidth: 1,
    borderColor: '#333',
  },
  resultHeader: {
    marginBottom: 12,
  },
  resultTitle: {
    fontSize: 24,
    fontWeight: 'bold',
    color: '#FFF',
    textAlign: 'center',
  },
  resultSubject: {
    fontSize: 18,
    color: '#BBB',
    textAlign: 'center',
    marginBottom: 16,
  },
  scoreContainer: {
    backgroundColor: '#2A2A2A',
    borderRadius: 8,
    padding: 16,
    marginBottom: 12,
  },
  scoreRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginVertical: 4,
  },
  scoreLabel: {
    fontSize: 16,
    color: '#AAA',
  },
  scoreValue: {
    fontSize: 18,
    fontWeight: 'bold',
    color: '#FFF',
  },
  resultMessage: {
    fontSize: 14,
    color: '#888',
    textAlign: 'center',
    fontStyle: 'italic',
  },
  topMatches: {
    backgroundColor: '#2A2A2A',
    borderRadius: 8,
    padding: 12,
    marginBottom: 12,
  },
  topMatchesTitle: {
    fontSize: 14,
    color: '#AAA',
    marginBottom: 8,
    fontWeight: '600',
  },
  topMatchItem: {
    fontSize: 14,
    color: '#CCC',
    marginVertical: 2,
  },
});
