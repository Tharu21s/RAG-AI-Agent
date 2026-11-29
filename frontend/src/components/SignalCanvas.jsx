import React, { useRef, useMemo, useEffect, useState } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import gsap from 'gsap';

// Vertex Shader: Crisp 1.5-2.5px round points, subtle noise drift & light mouse parallax
const vertexShader = `
  uniform float uTime;
  uniform vec2 uMouse;
  uniform float uPulse;
  uniform float uDpr;
  
  attribute float aSize;
  attribute vec3 aColor;
  attribute vec3 aTargetColor;
  attribute float aIsRetrieved;
  attribute float aBaseAlpha;
  
  varying vec3 vColor;
  varying float vAlpha;
  
  void main() {
    vec3 pos = position;
    
    // Slow, subtle noise drift
    float driftX = sin(uTime * 0.22 + position.z * 0.6) * 0.14;
    float driftY = cos(uTime * 0.18 + position.x * 0.6) * 0.14;
    float driftZ = sin(uTime * 0.16 + position.y * 0.6) * 0.14;
    
    // Light mouse parallax
    pos.x += driftX + (uMouse.x * 0.25);
    pos.y += driftY + (uMouse.y * 0.25);
    pos.z += driftZ;
    
    vec3 finalColor = mix(aColor, aTargetColor, uPulse * aIsRetrieved);
    vColor = finalColor;
    vAlpha = mix(aBaseAlpha, 0.95, uPulse * aIsRetrieved);
    
    vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
    
    // Point size 1.5-2.5px at DPR 1, clamped between 1.0 and 3.5
    float ptSize = aSize * uDpr;
    if (aIsRetrieved > 0.5 && uPulse > 0.1) {
      ptSize *= (1.0 + uPulse * 1.1);
    }
    
    gl_PointSize = clamp(ptSize, 1.0, 3.5);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const fragmentShader = `
  precision mediump float;
  varying vec3 vColor;
  varying float vAlpha;
  
  void main() {
    // Sharp round circular point cutout (no blur, no bloom)
    vec2 center = gl_PointCoord - vec2(0.5);
    if (length(center) > 0.48) {
      discard;
    }
    gl_FragColor = vec4(vColor, vAlpha);
  }
`;

function PointCloud({ isDiving, isSearching }) {
  const pointsRef = useRef();
  const materialRef = useRef();
  const mouseRef = useRef({ x: 0, y: 0, targetX: 0, targetY: 0 });
  const pulseRef = useRef(0);
  const { camera, gl } = useThree();

  // Exactly 2,000 points (calm atmosphere, not loud)
  const COUNT = 2000;

  const { positions, colors, targetColors, sizes, alphas, isRetrievedArray } = useMemo(() => {
    const pos = new Float32Array(COUNT * 3);
    const col = new Float32Array(COUNT * 3);
    const tarCol = new Float32Array(COUNT * 3);
    const sz = new Float32Array(COUNT);
    const alp = new Float32Array(COUNT);
    const retrieved = new Float32Array(COUNT);

    const cGraphite = new THREE.Color('#6B675F');
    const cOrange = new THREE.Color('#FF4A1C'); // BM25
    const cCobalt = new THREE.Color('#2A3BFF'); // Dense

    for (let i = 0; i < COUNT; i++) {
      // Natural spatial cluster
      const u = Math.random();
      const v = Math.random();
      const theta = u * 2.0 * Math.PI;
      const phi = Math.acos(2.0 * v - 1.0);
      const r = Math.cbrt(Math.random()) * 7.5;

      pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pos[i * 3 + 2] = r * Math.cos(phi) * 0.75;

      // Exactly ~15 points are drifting orange or cobalt; the rest are graphite at ~35% opacity
      const isSpecial = i < 16;
      if (isSpecial) {
        const specialColor = i % 2 === 0 ? cOrange : cCobalt;
        col[i * 3] = specialColor.r;
        col[i * 3 + 1] = specialColor.g;
        col[i * 3 + 2] = specialColor.b;
        alp[i] = 0.75;
      } else {
        col[i * 3] = cGraphite.r;
        col[i * 3 + 1] = cGraphite.g;
        col[i * 3 + 2] = cGraphite.b;
        alp[i] = 0.35; // Graphite at ~35% opacity
      }

      // Top-k retrieved points pulse only after submit
      const isTopK = i < 30;
      retrieved[i] = isTopK ? 1.0 : 0.0;

      const targetColor = i % 2 === 0 ? cOrange : cCobalt;
      tarCol[i * 3] = targetColor.r;
      tarCol[i * 3 + 1] = targetColor.g;
      tarCol[i * 3 + 2] = targetColor.b;

      // 1.5 to 2.5px point size
      sz[i] = 1.6 + Math.random() * 0.8;
    }

    return {
      positions: pos,
      colors: col,
      targetColors: tarCol,
      sizes: sz,
      alphas: alp,
      isRetrievedArray: retrieved,
    };
  }, []);

  // Window mouse listener for parallax
  useEffect(() => {
    const handleMouseMove = (e) => {
      const nx = (e.clientX / window.innerWidth) * 2 - 1;
      const ny = -(e.clientY / window.innerHeight) * 2 + 1;
      mouseRef.current.targetX = nx * 0.5;
      mouseRef.current.targetY = ny * 0.5;
    };
    window.addEventListener('mousemove', handleMouseMove, { passive: true });
    return () => window.removeEventListener('mousemove', handleMouseMove);
  }, []);

  // Camera dive & pulse ONLY upon submit
  useEffect(() => {
    if (isDiving) {
      gsap.to(camera.position, {
        z: 3.5,
        duration: 0.9,
        ease: 'power3.inOut',
      });
      gsap.to(pulseRef, {
        current: 1,
        duration: 0.45,
        repeat: 2,
        yoyo: true,
        ease: 'power2.inOut',
      });
    } else {
      gsap.to(camera.position, {
        z: 13.5,
        duration: 0.6,
        ease: 'power2.out',
      });
      pulseRef.current = 0;
    }
  }, [isDiving, camera]);

  useFrame((state) => {
    if (!materialRef.current) return;

    mouseRef.current.x += (mouseRef.current.targetX - mouseRef.current.x) * 0.04;
    mouseRef.current.y += (mouseRef.current.targetY - mouseRef.current.y) * 0.04;

    materialRef.current.uniforms.uTime.value = state.clock.elapsedTime;
    materialRef.current.uniforms.uMouse.value.set(mouseRef.current.x, mouseRef.current.y);
    materialRef.current.uniforms.uPulse.value = pulseRef.current;
    materialRef.current.uniforms.uDpr.value = gl.getPixelRatio();
  });

  const uniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uMouse: { value: new THREE.Vector2(0, 0) },
      uPulse: { value: 0 },
      uDpr: { value: 1.0 },
    }),
    []
  );

  useEffect(() => {
    return () => {
      if (pointsRef.current) {
        if (pointsRef.current.geometry) pointsRef.current.geometry.dispose();
        if (pointsRef.current.material) pointsRef.current.material.dispose();
      }
    };
  }, []);

  return (
    <points ref={pointsRef}>
      <bufferGeometry>
        <bufferAttribute
          attach="attributes-position"
          count={positions.length / 3}
          array={positions}
          itemSize={3}
        />
        <bufferAttribute
          attach="attributes-aColor"
          count={colors.length / 3}
          array={colors}
          itemSize={3}
        />
        <bufferAttribute
          attach="attributes-aTargetColor"
          count={targetColors.length / 3}
          array={targetColors}
          itemSize={3}
        />
        <bufferAttribute
          attach="attributes-aSize"
          count={sizes.length}
          array={sizes}
          itemSize={1}
        />
        <bufferAttribute
          attach="attributes-aBaseAlpha"
          count={alphas.length}
          array={alphas}
          itemSize={1}
        />
        <bufferAttribute
          attach="attributes-aIsRetrieved"
          count={isRetrievedArray.length}
          array={isRetrievedArray}
          itemSize={1}
        />
      </bufferGeometry>
      <shaderMaterial
        ref={materialRef}
        vertexShader={vertexShader}
        fragmentShader={fragmentShader}
        uniforms={uniforms}
        transparent={true}
        depthWrite={false}
      />
    </points>
  );
}

export function SignalCanvas({ isDiving = false, isSearching = false }) {
  const [webglSupported, setWebglSupported] = useState(true);
  const [isTabVisible, setIsTabVisible] = useState(true);

  useEffect(() => {
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
      if (!gl) setWebglSupported(false);
    } catch {
      setWebglSupported(false);
    }
  }, []);

  useEffect(() => {
    const handleVisibility = () => {
      setIsTabVisible(document.visibilityState === 'visible');
    };
    document.addEventListener('visibilitychange', handleVisibility);
    return () => document.removeEventListener('visibilitychange', handleVisibility);
  }, []);

  const prefersReducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  if (!webglSupported) {
    return null;
  }

  return (
    <div className="absolute inset-0 z-0 overflow-hidden pointer-events-none select-none signal-canvas-mask">
      <Canvas
        camera={{ position: [2.5, 0, 13.5], fov: 45, near: 0.1, far: 100 }}
        dpr={[1, 1.75]}
        frameloop={isTabVisible && !prefersReducedMotion ? 'always' : 'demand'}
        gl={{ antialias: false, alpha: true, powerPreference: 'high-performance' }}
      >
        <PointCloud isDiving={isDiving && !prefersReducedMotion} isSearching={isSearching} />
      </Canvas>
    </div>
  );
}
