"""
Interactive 3D Anatomical Eye Explorer (WebGL / Three.js)
=========================================================
Renders a real-time, interactive 3D model of the human eye with:
  1. Cornea & Anterior Chamber (Clear dome)
  2. Iris & Pupil aperture (Aperture modulation)
  3. Crystalline Lens (Refractive center)
  4. Sclera & Choroid (Outer shell)
  5. Retina & Macula / Fovea (Inner posterior layer)
  6. Optic Nerve Head & Disc (Posterior neuro-vascular bundle)
  7. Dynamic Pathology Highlighting based on clinical diagnosis!
"""

import json

def get_3d_eye_html(condition="normal", confidence=95.0, severity="Normal"):
    """
    Generates an interactive Three.js 3D Eye widget with dynamic pathology glowing.
    """
    cond_lower = str(condition).lower()
    
    # Determine which anatomical structure to highlight
    highlight_target = "retina"
    highlight_color = 0x22c55e  # Green by default
    status_label = "Healthy Ocular Structures"
    
    if any(k in cond_lower for k in ["glaucoma", "disc_edema", "optic"]):
        highlight_target = "optic_nerve"
        highlight_color = 0xef4444  # Red
        status_label = "Optic Nerve Head / Disc Cupping Involved"
    elif any(k in cond_lower for k in ["cataract"]):
        highlight_target = "lens"
        highlight_color = 0x06b6d4  # Cyan/Opacified
        status_label = "Crystalline Lens Nuclear Opacity Involved"
    elif any(k in cond_lower for k in ["amd", "macular", "central_serous", "cscr"]):
        highlight_target = "macula"
        highlight_color = 0xf59e0b  # Amber
        status_label = "Macular Lutea / Foveal Photoreceptors Involved"
    elif any(k in cond_lower for k in ["detachment", "diabetic", "dr", "retinitis"]):
        highlight_target = "retina"
        highlight_color = 0xdc2626  # Crimson
        status_label = "Neurosensory Retinal Layer Involved"
    elif any(k in cond_lower for k in ["uveitis", "strabismus", "proptosis"]):
        highlight_target = "anterior"
        highlight_color = 0xa855f7  # Purple
        status_label = "Anterior Segment & Uveal Tract Involved"

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <style>
        body {{
          margin: 0;
          padding: 0;
          overflow: hidden;
          background: radial-gradient(circle at center, #0f172a 0%, #020617 100%);
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          color: #f8fafc;
        }}
        #canvas-container {{
          width: 100%;
          height: 380px;
          position: relative;
        }}
        .hud-overlay {{
          position: absolute;
          top: 12px;
          left: 14px;
          background: rgba(15, 23, 42, 0.75);
          backdrop-filter: blur(8px);
          border: 1px solid rgba(255, 255, 255, 0.1);
          border-radius: 8px;
          padding: 8px 14px;
          font-size: 12px;
          pointer-events: none;
          z-index: 10;
        }}
        .hud-title {{
          font-weight: 700;
          color: #38bdf8;
          text-transform: uppercase;
          letter-spacing: 0.5px;
          margin-bottom: 2px;
        }}
        .hud-badge {{
          display: inline-block;
          padding: 2px 8px;
          border-radius: 4px;
          background: rgba(56, 189, 248, 0.2);
          color: #bae6fd;
          font-weight: 600;
          font-size: 11px;
          margin-top: 4px;
        }}
        .controls-hint {{
          position: absolute;
          bottom: 10px;
          right: 14px;
          font-size: 11px;
          color: #94a3b8;
          background: rgba(15, 23, 42, 0.6);
          padding: 4px 8px;
          border-radius: 4px;
          pointer-events: none;
        }}
      </style>
      <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
      <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    </head>
    <body>
      <div id="canvas-container">
        <div class="hud-overlay">
          <div class="hud-title">👁️ 3D Bio-Anatomy Digital Twin</div>
          <div>Target Focus: <b>{status_label}</b></div>
          <div class="hud-badge">Diagnosis: {condition.upper()} ({confidence:.1f}%)</div>
        </div>
        <div class="controls-hint">🖱️ Left Click: Rotate | Scroll: Zoom | Right Click: Pan</div>
      </div>

      <script>
        const container = document.getElementById('canvas-container');
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 1000);
        camera.position.set(0, 0, 8);

        const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
        renderer.setSize(container.clientWidth, container.clientHeight);
        renderer.setPixelRatio(window.devicePixelRatio);
        container.appendChild(renderer.domElement);

        const controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.05;
        controls.autoRotate = true;
        controls.autoRotateSpeed = 1.2;

        // Ambient & Directional Lighting
        const ambLight = new THREE.AmbientLight(0xffffff, 0.7);
        scene.add(ambLight);

        const dirLight = new THREE.DirectionalLight(0x38bdf8, 1.2);
        dirLight.position.set(5, 10, 7);
        scene.add(dirLight);

        const backLight = new THREE.DirectionalLight(0xec4899, 0.6);
        backLight.position.set(-5, -5, -5);
        scene.add(backLight);

        // Group to hold the entire anatomical eye model
        const eyeGroup = new THREE.Group();
        scene.add(eyeGroup);

        // 1. Sclera (Outer White Globe)
        const scleraGeo = new THREE.SphereGeometry(2.2, 48, 48);
        const scleraMat = new THREE.MeshStandardMaterial({{
          color: 0xf1f5f9,
          roughness: 0.3,
          metalness: 0.1,
          transparent: true,
          opacity: 0.88
        }});
        const sclera = new THREE.Mesh(scleraGeo, scleraMat);
        eyeGroup.add(sclera);

        // 2. Cornea (Anterior Clear Bulge)
        const corneaGeo = new THREE.SphereGeometry(1.2, 32, 32, 0, Math.PI * 2, 0, Math.PI * 0.45);
        const corneaMat = new THREE.MeshPhysicalMaterial({{
          color: 0xffffff,
          transmission: 0.95,
          opacity: 1,
          transparent: true,
          roughness: 0.05,
          ior: 1.376
        }});
        const cornea = new THREE.Mesh(corneaGeo, corneaMat);
        cornea.position.z = 1.35;
        eyeGroup.add(cornea);

        // 3. Iris (Anterior Pigmented Ring)
        const irisGeo = new THREE.RingGeometry(0.35, 1.05, 32);
        const irisMat = new THREE.MeshStandardMaterial({{
          color: 0x1d4ed8, // Deep Royal Blue Iris
          roughness: 0.5,
          side: THREE.DoubleSide
        }});
        const iris = new THREE.Mesh(irisGeo, irisMat);
        iris.position.z = 1.95;
        eyeGroup.add(iris);

        // 4. Pupil (Black Central Aperture)
        const pupilGeo = new THREE.CircleGeometry(0.35, 32);
        const pupilMat = new THREE.MeshBasicMaterial({{ color: 0x000000 }});
        const pupil = new THREE.Mesh(pupilGeo, pupilMat);
        pupil.position.z = 1.96;
        eyeGroup.add(pupil);

        // 5. Crystalline Lens (Biconvex Optical Body)
        const lensGeo = new THREE.SphereGeometry(0.65, 32, 16);
        lensGeo.scale(1, 1, 0.45);
        const lensMat = new THREE.MeshPhysicalMaterial({{
          color: {hex(highlight_color) if highlight_target == "lens" else "0xe2e8f0"},
          transmission: 0.85,
          transparent: true,
          roughness: 0.1,
          emissive: {hex(highlight_color) if highlight_target == "lens" else "0x000000"},
          emissiveIntensity: 0.6
        }});
        const lens = new THREE.Mesh(lensGeo, lensMat);
        lens.position.z = 1.45;
        eyeGroup.add(lens);

        // 6. Optic Nerve Head (Posterior Neurovascular Cylinder)
        const nerveGeo = new THREE.CylinderGeometry(0.32, 0.38, 1.6, 24);
        nerveGeo.rotateX(Math.PI / 2);
        const nerveMat = new THREE.MeshStandardMaterial({{
          color: {hex(highlight_color) if highlight_target == "optic_nerve" else "0xfbbf24"},
          emissive: {hex(highlight_color) if highlight_target == "optic_nerve" else "0x000000"},
          emissiveIntensity: 0.8,
          roughness: 0.6
        }});
        const nerve = new THREE.Mesh(nerveGeo, nerveMat);
        nerve.position.set(-0.4, 0.1, -2.6);
        eyeGroup.add(nerve);

        // 7. Macula / Fovea Centralis Marker
        const maculaGeo = new THREE.SphereGeometry(0.25, 16, 16);
        const maculaMat = new THREE.MeshBasicMaterial({{
          color: {hex(highlight_color) if highlight_target == "macula" else "0xf59e0b"},
          wireframe: true
        }});
        const macula = new THREE.Mesh(maculaGeo, maculaMat);
        macula.position.set(0.5, 0, -2.15);
        eyeGroup.add(macula);

        // Pulsing animation for highlighted pathology
        let clock = new THREE.Clock();
        function animate() {{
          requestAnimationFrame(animate);
          const t = clock.getElapsedTime();
          
          // Subtle anatomical pulsing of pathology
          if ("{highlight_target}" === "optic_nerve") {{
            nerve.scale.set(1 + 0.08 * Math.sin(t * 3), 1 + 0.08 * Math.sin(t * 3), 1);
          }} else if ("{highlight_target}" === "macula") {{
            macula.scale.setScalar(1 + 0.15 * Math.sin(t * 4));
          }} else if ("{highlight_target}" === "lens") {{
            lensMat.emissiveIntensity = 0.4 + 0.3 * Math.sin(t * 3);
          }} else if ("{highlight_target}" === "retina") {{
            scleraMat.emissive = new THREE.Color({hex(highlight_color)});
            scleraMat.emissiveIntensity = 0.15 + 0.1 * Math.sin(t * 2);
          }}

          controls.update();
          renderer.render(scene, camera);
        }}

        animate();

        window.addEventListener('resize', () => {{
          camera.aspect = container.clientWidth / container.clientHeight;
          camera.updateProjectionMatrix();
          renderer.setSize(container.clientWidth, container.clientHeight);
        }});
      </script>
    </body>
    </html>
    """
    return html_code
