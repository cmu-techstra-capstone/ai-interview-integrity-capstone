import React, { useEffect, useState } from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import LiveRoute, { readLiveRoute } from "./live/LivePage";
import "./styles.css";
import "./live/live.css";

// `#/live` and `#/live/<session-id>` show stored real Meet sessions; every other route is the
// existing review dashboard, unchanged.
function Root() {
  const [live, setLive] = useState(() => readLiveRoute() !== null);
  useEffect(() => {
    const onHash = () => setLive(readLiveRoute() !== null);
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  return live ? <LiveRoute /> : <App />;
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Root />
  </React.StrictMode>,
);
