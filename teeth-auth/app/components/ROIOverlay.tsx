import React from 'react';
import { View, StyleSheet, Dimensions } from 'react-native';

const { width: SCREEN_WIDTH, height: SCREEN_HEIGHT } = Dimensions.get('window');

// ROI dimensions: left=0.375*W, top=0.5*H, width=0.5*W, height=0.12*H
const ROI_LEFT = 0.375;
const ROI_TOP = 0.5;
const ROI_WIDTH = 0.5;
const ROI_HEIGHT = 0.12;

interface ROIOverlayProps {
  visible?: boolean;
}

/**
 * Overlay component that displays a white rectangle for ROI guidance
 * Shows user where to position their teeth for capture
 */
export default function ROIOverlay({ visible = true }: ROIOverlayProps) {
  if (!visible) return null;

  const roiStyle = {
    position: 'absolute' as const,
    left: ROI_LEFT * SCREEN_WIDTH,
    top: ROI_TOP * SCREEN_HEIGHT,
    width: ROI_WIDTH * SCREEN_WIDTH,
    height: ROI_HEIGHT * SCREEN_HEIGHT,
    borderWidth: 3,
    borderColor: '#FFFFFF',
    borderRadius: 8,
    backgroundColor: 'transparent',
  };

  return (
    <View style={styles.container} pointerEvents="none">
      {/* Semi-transparent overlay */}
      <View style={styles.overlay} />
      
      {/* ROI rectangle */}
      <View style={roiStyle}>
        {/* Corner indicators */}
        <View style={[styles.corner, styles.topLeft]} />
        <View style={[styles.corner, styles.topRight]} />
        <View style={[styles.corner, styles.bottomLeft]} />
        <View style={[styles.corner, styles.bottomRight]} />
      </View>
      
      {/* Instruction text area (above ROI) */}
      <View style={styles.instructionArea}>
        <View style={styles.instructionBox}>
          <View style={styles.instructionText} />
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'center',
    alignItems: 'center',
  },
  overlay: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: 'rgba(0, 0, 0, 0.3)',
  },
  corner: {
    position: 'absolute',
    width: 20,
    height: 20,
    borderColor: '#FFFFFF',
    backgroundColor: 'transparent',
  },
  topLeft: {
    top: -2,
    left: -2,
    borderTopWidth: 4,
    borderLeftWidth: 4,
  },
  topRight: {
    top: -2,
    right: -2,
    borderTopWidth: 4,
    borderRightWidth: 4,
  },
  bottomLeft: {
    bottom: -2,
    left: -2,
    borderBottomWidth: 4,
    borderLeftWidth: 4,
  },
  bottomRight: {
    bottom: -2,
    right: -2,
    borderBottomWidth: 4,
    borderRightWidth: 4,
  },
  instructionArea: {
    position: 'absolute',
    top: ROI_TOP * SCREEN_HEIGHT - 80,
    alignItems: 'center',
    width: '100%',
  },
  instructionBox: {
    backgroundColor: 'rgba(0, 0, 0, 0.7)',
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 8,
  },
  instructionText: {
    // Text will be rendered by parent component
  },
});

/**
 * Get ROI coordinates for image cropping
 */
export function getROICoordinates() {
  return {
    x: ROI_LEFT * SCREEN_WIDTH,
    y: ROI_TOP * SCREEN_HEIGHT,
    width: ROI_WIDTH * SCREEN_WIDTH,
    height: ROI_HEIGHT * SCREEN_HEIGHT,
  };
}
