// Accounts and saved scans. Used by the website (account.html) and by the scanner app.
// Needs config.js and the three files in firebase/ loaded first.
const Account = (() => {
  const on = typeof firebaseConfig !== "undefined" && !!firebaseConfig;
  let auth, db, user = null, stop = null, scans = [], known = false;
  const listeners = [];
  if (on) {
    firebase.initializeApp(firebaseConfig);
    auth = firebase.auth(); db = firebase.firestore();
    auth.onAuthStateChanged(u => {
      user = u; known = true; scans = [];
      if (stop) { stop(); stop = null; }
      listeners.forEach(f => f());
    });
  }
  const mine = () => db.collection("users").doc(user.uid).collection("scans");
  const save = (r, model, note) => mine().add({
    score: r.score, cutoff: r.cutoff, flagged: r.flagged, model: model.slice(0, 80), note: note.trim().slice(0, 60),
    at: firebase.firestore.FieldValue.serverTimestamp() });

  function say(e) {
    const c = (e && e.code || "").replace("auth/", "");
    return {
      "email-already-in-use": "That email already has an account. Sign in instead.",
      "invalid-email": "That email address doesn't look right.",
      "weak-password": "Use a longer password.", "password-does-not-meet-requirements": "Use a stronger password.",
      "wrong-password": "Wrong email or password.", "user-not-found": "Wrong email or password.",
      "invalid-credential": "Wrong email or password.", "invalid-login-credentials": "Wrong email or password.",
      "too-many-requests": "Too many tries. Wait a few minutes and try again.",
      "network-request-failed": "No connection. Check your internet and try again.", "unavailable": "No connection. Check your internet and try again.",
      "permission-denied": "The database refused this. Its rules may not be published yet.",
      "operation-not-allowed": "Email sign-in is not switched on in Firebase yet."
    }[c] || "Something went wrong. Please try again.";
  }
  function el(tag, props = {}, ...kids) { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; }

  const css = `
.acc p{color:var(--soft);margin:0 0 14px;max-width:62ch}.acc h2{font-size:27px;margin:0 0 8px}
.acc form{display:grid;gap:16px;max-width:400px;margin:20px 0}.acc label{display:grid;gap:6px;font-weight:600}
.acc label.tick{display:flex;gap:10px;align-items:flex-start;font-weight:400;color:var(--soft)}.acc label.tick input{width:20px;height:20px;flex:none;margin:.15em 0 0;accent-color:var(--deep)}
.acc input:not([type=checkbox]){background:var(--sheet);border:1px solid #a9bcc6;border-radius:12px;padding:12px 14px;width:100%}
.acc button.go{justify-content:center}
.acc button.link{background:none;border:0;padding:8px 0;color:var(--deep);text-decoration:underline;text-align:left;cursor:pointer}
.acc .row{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:0 0 14px}
.acc .msg{color:var(--ink);min-height:1.6em;margin:0}.acc .wide{overflow-x:auto;margin:0 0 24px}
.acc table{border-collapse:collapse;width:100%;font-size:16px;font-variant-numeric:tabular-nums}
.acc th,.acc td{text-align:left;padding:10px 16px 10px 0;border-bottom:1px solid var(--line)}.acc th{color:var(--soft);font-weight:600;font-size:14px}
.acc td.hot{color:var(--rust);font-weight:640}.acc td button{min-height:36px;padding:4px 12px;font-size:14px;border-radius:10px}
.acc summary{cursor:pointer;color:var(--deep)}`;

  function mount(box, opts = {}) {
    document.head.append(el("style", { textContent: css }));
    box.classList.add("acc");
    let mode = location.hash === "#new" ? "new" : "in", table, note;
    const show = () => {
      if (!on) return box.replaceChildren(el("h2", { textContent: "Accounts are not open yet" }), el("p", { textContent: "The scanner works without one." }));
      if (!known) return box.replaceChildren(el("p", { textContent: "Loading…" }));
      user ? inside() : outside();
    };
    function outside(text = "") {
      const make = mode === "new", msg = el("p", { className: "msg", textContent: text }); msg.setAttribute("role", "status");
      const email = el("input", { type: "email", required: true, autocomplete: "email" });
      const pass = el("input", { type: "password", required: true, minLength: make ? 8 : 1, autocomplete: make ? "new-password" : "current-password" });
      const go = el("button", { className: "btn go", textContent: make ? "Create account" : "Sign in" });
      const form = el("form", {}, el("label", {}, "Email", email), el("label", {}, make ? "Password (8 or more characters)" : "Password", pass));
      if (make) form.append(el("label", { className: "tick" }, el("input", { type: "checkbox", required: true }),
        el("span", { textContent: "I am 13 or older, and I'm OK with my email and saved scores being stored." })));
      form.append(go, msg);
      form.onsubmit = async e => {
        e.preventDefault(); go.disabled = true; msg.textContent = "";
        try { await (make ? auth.createUserWithEmailAndPassword(email.value, pass.value) : auth.signInWithEmailAndPassword(email.value, pass.value)); }
        catch (x) { msg.textContent = say(x); go.disabled = false; }
      };
      const swap = el("button", { className: "link", textContent: make ? "Already have an account? Sign in" : "New here? Create an account", onclick: () => { mode = make ? "in" : "new"; outside(); } });
      const parts = [el("h2", { textContent: make ? "Create an account" : "Sign in" }),
        el("p", { textContent: "Save your scan scores and see them on any computer. X-ray images are never saved." }), form, swap];
      if (!make) parts.push(el("br"), el("button", { className: "link", textContent: "Forgot your password?", onclick: async () => {
        if (!email.value || !email.checkValidity()) { msg.textContent = "Type your email above first."; return email.focus(); }
        try { await auth.sendPasswordResetEmail(email.value); } catch (x) { if (x.code !== "auth/user-not-found") return msg.textContent = say(x); }
        msg.textContent = "If that email has an account, a reset link is on its way. Check spam too.";
      } }));
      box.replaceChildren(...parts);
    }
    function inside() {
      note = el("p", { className: "msg" }); note.setAttribute("role", "status");
      table = el("div", { className: "wide" }, el("p", { textContent: "Loading your scans…" }));
      const pass = el("input", { type: "password", required: true, autocomplete: "current-password" });
      const gone = el("button", { className: "btn", textContent: "Delete my account and all saved scans" });
      const form = el("form", {}, el("label", {}, "Type your password to confirm", pass), gone);
      form.onsubmit = async e => {
        e.preventDefault(); gone.disabled = true; note.textContent = "Deleting…";
        const me = user;
        try {
          await me.reauthenticateWithCredential(firebase.auth.EmailAuthProvider.credential(me.email, pass.value));
          for (;;) {
            const some = await mine().limit(400).get({ source: "server" });
            if (some.empty) break;
            const b = db.batch(); some.forEach(d => b.delete(d.ref)); await b.commit();
          }
          await me.delete(); mode = "new"; outside("Your account and saved scans are deleted.");
        } catch (x) { note.textContent = say(x).replace("email or ", ""); gone.disabled = false; }
      };
      box.replaceChildren(el("h2", { textContent: "Your saved scans" }), el("p", { textContent: "Signed in as " + user.email }),
        el("div", { className: "row" }, el("button", { className: "btn", textContent: "Download my data", onclick: download }), el("button", { className: "btn", textContent: "Sign out", onclick: () => { mode = "in"; auth.signOut(); } })),
        note, table, el("details", {}, el("summary", { textContent: "Delete account" }), form));
      stop = mine().orderBy("at", "desc").limit(1000).onSnapshot(s => {
        scans = s.docs.map(d => ({ id: d.id, ...d.data({ serverTimestamps: "estimate" }) })); list();
      }, x => { if (user) table.replaceChildren(el("p", { textContent: say(x) })); });
    }
    function list() {
      if (!scans.length) return table.replaceChildren(el("p", { textContent: opts.empty || "Nothing saved yet. Scan an X-ray, then press Save." }));
      const head = el("tr", {}, ...["Saved", "Note", "Score", "Result", "Model", ""].map(t => el("th", { textContent: t })));
      table.replaceChildren(el("table", {}, el("thead", {}, head), el("tbody", {}, ...scans.map(s => el("tr", {},
        el("td", { textContent: s.at.toDate().toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) }), el("td", { textContent: s.note || "–" }),
        el("td", { textContent: s.score.toFixed(3) }), el("td", { textContent: s.flagged ? "Flagged" : "Not flagged", className: s.flagged ? "hot" : "" }),
        el("td", { textContent: s.model }),
        el("td", {}, el("button", { className: "btn", textContent: "Delete", ariaLabel: "Delete scan " + (s.note || s.score.toFixed(3)), onclick: () => mine().doc(s.id).delete().catch(x => note.textContent = say(x)) })))))));
    }
    function download() {
      const q = t => '"' + String(t).replace(/^([=+\-@])/, "'$1").replace(/"/g, '""') + '"';
      const text = "saved,note,score,cutoff,flagged,model\n" + scans.map(s => [s.at.toDate().toISOString(), q(s.note), s.score, s.cutoff, s.flagged, q(s.model)].join(",")).join("\n");
      el("a", { href: URL.createObjectURL(new Blob([text], { type: "text/csv" })), download: "my_scans.csv" }).click();
    }
    listeners.push(show); show();
  }
  return { on, mount, save, say, onChange: f => listeners.push(f), get user() { return user; } };
})();
