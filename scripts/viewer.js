"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const host = $("model"), hint = $("hint"), poster = $("poster");
  const viewer = document.querySelector(".viewer-main"), slot = viewer.parentElement;
  const inspection = $("inspection");
  // The rendered stills use these Y, X, Z rotations. The remaining views use the
  // common thumbnail camera. Both parts always receive the same transform.
  const stills = {
    showme_0486: ["hammer", [-17,-5,4]],
    showme_0393: ["ring", [-3,-7,-6]],
    hot3d_0492: ["small container", [28,-16,5]],
    hot3d_0269: ["spatula", [-167,8,-18]],
    hocap_0210: ["flat rectangular object", [-53,2,3]],
    hocap_0454: ["bottle", [36,-7,-4]]
  };
  const gallery = window.JIGAR_GALLERY;
  const owner = new Map(gallery.flatMap(ds => ds.items.map(id => [id,ds])));
  const code = id => id.split("_")[1];
  const image = id => stills[id] ? "assets/figures/" + id + ".webp" : "gallery/thumbs/" + id + ".png";
  const label = id => owner.get(id).name + " " + code(id);
  const layers = [$("hand"), $("object")], visible = [true,true];
  const grid = $("thumbnails"), pending = new Set();
  let current, active, renderer, controls, scene, camera, pair, materials, loader;

  const tabs = gallery.map(ds => {
    const button = document.createElement("button");
    button.dataset.id = ds.id;
    button.textContent = ds.name;
    button.onclick = () => {
      if (ds !== current) choose(ds, ds.items[0]);
    };
    $("collections").append(button);
    return button;
  });
  function switchSet(ds) {
    current = ds;
    tabs.forEach((tab,i) => tab.setAttribute("aria-pressed", String(gallery[i] === ds)));
    grid.replaceChildren(...ds.items.map(id => {
      const button = document.createElement("button");
      button.dataset.case = id;
      button.title = label(id) + (stills[id] ? " · " + stills[id][0] : "");
      button.setAttribute("aria-label",button.title);
      button.onclick = () => choose(ds,id);
      const img = new Image();
      img.src = image(id);
      img.alt = "";
      button.append(img);
      return button;
    }));
  }
  function step(delta) {
    const ids = current.items;
    choose(current, ids[(ids.indexOf(active) + ids.length + delta) % ids.length]);
  }
  $("previous").onclick = () => step(-1);
  $("next").onclick = () => step(1);
  $("collections").hidden = false;
  document.querySelector(".picker").hidden = false;
  document.querySelector(".viewer-tools").hidden = false;

  function render() {
    if (renderer && controls.enabled) renderer.render(scene,camera);
  }
  function resize() {
    if (!renderer || !host.clientWidth) return;
    renderer.setSize(host.clientWidth,host.clientWidth,false);
    render();
  }
  function useStills() {
    host.classList.remove("live");
    host.removeAttribute("tabindex");
    host.style.touchAction = "pan-y";
    host.removeAttribute("data-ready");
    if (controls) controls.enabled = false;
    $("layers").hidden = $("home-view").hidden = true;
    hint.textContent = "Static preview";
  }
  function setLayers() {
    layers.forEach((button,i) => {
      button.setAttribute("aria-pressed",String(visible[i]));
      if (pair?.children[i]) pair.children[i].visible = visible[i];
    });
    if (!visible.every(Boolean)) host.classList.add("live");
    render();
  }
  layers.forEach((button,i) => button.onclick = () => {
    visible[i] = !visible[i];
    if (!visible[i]) visible[1-i] = true;
    setLayers();
  });
  function reset() {
    if (!controls?.enabled) return;
    controls.reset();
    visible.fill(true);
    setLayers();
    host.classList.toggle("live", !stills[active]);
  }
  $("home-view").onclick = reset;
  function syncZoom() {
    if (!controls?.enabled) return;
    const zoom = inspection.open || document.activeElement === host;
    controls.enableZoom = zoom;
    const touch = navigator.maxTouchPoints > 0 || matchMedia("(pointer: coarse)").matches;
    const zoomHint = touch ? "Drag · Pinch to zoom" : "Drag · Scroll to zoom";
    hint.innerHTML = '<svg aria-hidden="true"><use href="#orbit"/></svg>' +
      (zoom ? zoomHint : "Drag to rotate");
  }
  // Expanding moves the same canvas, retaining the camera and visibility state.
  const expand = $("open-model");
  function expanded(value) {
    expand.title = value ? "Close enlarged view" : "Enlarge 3D view";
    expand.setAttribute("aria-label",expand.title);
    expand.querySelector("use").setAttribute("href",value ? "#shrink" : "#expand");
    resize();
    syncZoom();
  }
  expand.onclick = () => {
    if (inspection.open) return inspection.close();
    slot.style.minHeight = slot.offsetHeight + "px";
    inspection.append(viewer);
    inspection.showModal();
    expanded(true);
    expand.focus({preventScroll:true});
  };
  inspection.addEventListener("close",() => {
    slot.append(viewer);
    slot.style.minHeight = "";
    expanded(false);
    expand.focus({preventScroll:true});
  });
  inspection.onclick = e => {if(e.target === inspection) inspection.close();};
  viewer.addEventListener("keydown",e => {
    if (e.altKey || e.metaKey || e.ctrlKey) return;
    if (e.key.toLowerCase()==="r") reset();
    if (e.target !== host && (e.key === "ArrowRight" || e.key === "ArrowLeft")) {
      e.preventDefault();
      step(e.key === "ArrowRight" ? 1 : -1);
    }
  });

  function init() {
    const canvas = document.createElement("canvas");
    const opts = {alpha:true,antialias:true,powerPreference:"low-power"};
    const context = canvas.getContext("webgl2",opts) || canvas.getContext("webgl",opts);
    if (!context || !window.THREE) return;
    renderer = new THREE.WebGLRenderer({...opts,canvas,context});
    renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.setPixelRatio(Math.min(devicePixelRatio,2));
    canvas.setAttribute("aria-hidden","true");
    host.append(canvas);
    scene = new THREE.Scene();
    camera = new THREE.OrthographicCamera(-1,1,1,-1,.01,100);
    camera.position.set(0,0,6);
    pair = new THREE.Group();
    scene.add(pair);
    scene.add(new THREE.HemisphereLight(0xfffcff,0xc5cff8,.405));
    for (const [x,y,z,power] of [[-3,5,4.5,.86],[4,2,-4,.84],[1,-4,1,.15]]) {
      const light = new THREE.DirectionalLight(0xffffff,power);
      light.position.set(x,y,z);
      scene.add(light);
    }
    materials = [0x7f8cd5,0xef9e54].map(hex => new THREE.MeshStandardMaterial({
      color:new THREE.Color(hex).convertSRGBToLinear(),roughness:.69,side:THREE.DoubleSide
    }));
    loader = new THREE.PLYLoader();
    controls = new THREE.OrbitControls(camera,host);
    controls.enablePan = false;
    controls.minZoom = .45;
    controls.maxZoom = 5;
    controls.rotateSpeed = .65;
    controls.addEventListener("change",() => {
      if (controls.enabled) host.classList.add("live");
      render();
    });
    host.addEventListener("focus",syncZoom);
    host.addEventListener("blur",syncZoom);
    host.addEventListener("pointerdown",() => host.focus({preventScroll:true}));
    host.addEventListener("keydown",event => {
      if (!controls.enabled || event.altKey || event.metaKey || event.ctrlKey) return;
      const dir = {ArrowRight:[1,0],ArrowLeft:[-1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[event.key];
      if (!dir) return;
      event.preventDefault();
      const pos = new THREE.Spherical().setFromVector3(camera.position);
      pos.theta -= dir[0] * .18;
      pos.phi += dir[1] * .18;
      camera.position.setFromSpherical(pos.makeSafe());
      controls.update();
    });
    canvas.addEventListener("webglcontextlost",() => {
      renderer = null;
      controls.dispose();
      useStills();
    });
    resize();
    if ("ResizeObserver" in window) new ResizeObserver(resize).observe(host);
    else addEventListener("resize",resize);
  }
  function clearMeshes() {
    while (pair.children.length) {
      const mesh = pair.children[0];
      pair.remove(mesh);
      mesh.geometry.dispose();
    }
  }
  function showMesh(id,encoded) {
    const angles = stills[id]?.[1] || [-14,8,0];
    const [yaw,pitch,roll] = angles.map(THREE.MathUtils.degToRad);
    const basis = new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(pitch,yaw,roll,"ZXY"));
    const box = new THREE.Box3();
    const geos = encoded.map(text => {
      const bytes = Uint8Array.from(atob(text),ch => ch.charCodeAt(0));
      const geo = loader.parse(bytes.buffer);
      geo.applyMatrix4(basis);
      geo.computeBoundingBox();
      box.union(geo.boundingBox);
      return geo;
    });
    const mid = box.getCenter(new THREE.Vector3());
    const span = box.getSize(new THREE.Vector3());
    const scale = (stills[id] ? 1.85 : 1.8) / Math.max(span.x,span.y);
    geos.forEach((geo,i) => {
      geo.translate(-mid.x,-mid.y,-mid.z);
      geo.scale(scale,scale,scale);
      geo.computeVertexNormals();
      pair.add(new THREE.Mesh(geo,materials[i]));
    });
    controls.reset();
    controls.enabled = true;
    host.style.touchAction = "none";
    host.tabIndex = 0;
    host.dataset.ready = id;
    $("layers").hidden = $("home-view").hidden = false;
    host.classList.toggle("live", !stills[id]);
    setLayers();
    syncZoom();
  }

  // These data scripts work on both file URLs and hosted project subdirectories.
  // Only attach the pair matching the most recent user selection.
  window.acceptPair = (id,hand,object) => {
    if (id !== active || !renderer) return;
    try {showMesh(id,[hand,object]);} catch {useStills();}
  };
  function showInput(id) {
    const photo = $("input-photo"), button = $("open-input"), status = $("input-status");
    const description = label(id) + " · RGB input";
    photo.alt = description;
    button.setAttribute("aria-label","Enlarge " + description);
    // Keep the previous frame out of view until the matching image has loaded.
    button.disabled = true;
    photo.style.visibility = "hidden";
    status.hidden = false;
    status.textContent = "Loading image…";
    photo.onload = () => {
      status.hidden = true;
      photo.style.visibility = "";
      button.disabled = false;
    };
    photo.onerror = () => { status.textContent = "Image unavailable"; };
    photo.src = "gallery/inputs/" + id + ".jpg";
  }
  function request(id) {
    showInput(id);
    poster.src = image(id);
    poster.alt = stills[id] ? "A hand holding a " + stills[id][0] : "Reconstruction for " + label(id);
    useStills();
    if (!renderer) return;
    clearMeshes();
    hint.textContent = "Loading 3D…";
    if (pending.has(id)) return;
    const script = document.createElement("script");
    pending.add(id);
    script.src = "gallery/mesh/" + id + ".js";
    script.onerror = script.onload = () => {
      script.remove();
      pending.delete(id);
      if (id === active && !host.dataset.ready) useStills();
    };
    document.head.append(script);
  }
  function choose(ds,id,writeHash = true) {
    if (current !== ds) switchSet(ds);
    for (const btn of grid.children) btn.setAttribute("aria-pressed",String(btn.dataset.case === id));
    const i = ds.items.indexOf(id);
    $("gallery-count").textContent = ds.name + " · " + (i+1) + " of " + ds.items.length;
    const example = $("example");
    example.textContent = owner.get(id).name;
    const number = document.createElement("span");
    number.textContent = code(id);
    example.append(number);
    const hash = "#" + id;
    example.href = hash;
    if (writeHash && location.hash !== hash) history.replaceState(null,"",hash);
    if (active === id) return;
    active = id;
    request(id);
  }
  function followLink() {
    const fragment = location.hash.slice(1);
    const id = fragment.replace(/^featured-/,"");
    if (!owner.has(id)) {
      if (!active) choose(gallery[0],gallery[0].items[0],false);
      if (/^(showme|hot3d|hocap)_[0-9]{4}$/.test(id)) {
        history.replaceState(null,"","#interactive");
        $("interactive").scrollIntoView({behavior:"instant"});
      }
      return;
    }
    // Older bookmarks may include a collection prefix. Canonicalize them to the dataset case.
    choose(owner.get(id),id,fragment !== id);
    const section = $("interactive");
    document.fonts.ready.then(() => {
      if (location.hash.slice(1) === id) section.scrollIntoView({behavior:"instant"});
    });
  }
  try {init();} catch {renderer = null;}
  window.addEventListener("hashchange",followLink);
  followLink();
})();
