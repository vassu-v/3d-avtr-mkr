// Puts solved poses on the avatar. Between two measurements the bones glide, so 15 to 25 measurements a second look smooth.
import * as THREE from "three";

export class Avatar {
  constructor(scene) {
    this.bones = {};
    this.rest = {};
    this.order = [];
    scene.traverse((o) => {
      if (!o.isBone) return;
      const n = o.name.replace(".", "");
      this.bones[n] = o;
      this.order.push(n);
      this.rest[n] = { p: o.getWorldPosition(new THREE.Vector3()), q: o.getWorldQuaternion(new THREE.Quaternion()) };
    });
    this.parent = Object.fromEntries(this.order.map((n) => [n, this.bones[n].parent?.isBone ? this.bones[n].parent.name.replace(".", "") : null]));
    this.rootInv = new THREE.Matrix4().compose(this.rest.root.p, this.rest.root.q, new THREE.Vector3(1, 1, 1)).invert();
    this.now = {};
    this.weight = 0;
    this.target = null;
    this.hip = null;
  }
  // solved pose -> turns inside each bone's parent
  locals({ D, root }) {
    const L = {}, I = new THREE.Quaternion(); // prettier-ignore
    for (const n of this.order) {
      if (!D[n]) continue;
      const p = this.parent[n], Dp = D[p] ?? I, Rp = this.rest[p]?.q ?? I; // prettier-ignore
      L[n] = Rp.clone().invert().multiply(Dp.clone().invert()).multiply(D[n]).multiply(this.rest[n].q).normalize();
    }
    return { q: L, hip: root.clone().applyMatrix4(this.rootInv) };
  }
  aim(pose) {
    this.target = this.locals(pose);
  }
  // rate: how fast the bones close in on the last measurement (1/s). on: live control wanted
  update(dt, rate, on) {
    this.weight = Math.min(1, Math.max(0, this.weight + (on && this.target ? dt / 0.45 : -dt / 0.45)));
    if (!this.weight || !this.target) return;
    const k = 1 - Math.exp(-dt * rate), w = this.weight * this.weight * (3 - 2 * this.weight); // prettier-ignore
    for (const n in this.target.q) {
      const q = (this.now[n] ??= this.target.q[n].clone());
      q.slerp(this.target.q[n], k);
      this.bones[n].quaternion.slerp(q, w);
    }
    this.hip ??= this.target.hip.clone();
    this.hip.lerp(this.target.hip, k);
    this.bones.hips.position.lerp(this.hip, w);
  }
  jump() {
    // show the target at once (tests, scrubbing in a video)
    for (const n in this.target.q) this.now[n] = this.target.q[n].clone();
    this.hip = this.target.hip.clone();
  }
}
