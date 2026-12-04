import React, { useEffect, useState } from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import ReviewApp from "./review/ReviewApp";
import "./styles.css";
import "./live/live.css";
import "./review/review.css";

// Real interviews are the home page (`#/`, `#/live`, `#/live/<session-id>`, which the Meet
// panel's "Open in dashboard" link uses). The original sample-data dashboard stays reachable
// at `#/interviews` and `#/overview`.
const isSample = () => /^#\/(interviews|overview)/.test(location.hash);

function Root() {
  const [sample, setSample] = useState(isSample);
  useEffect(() => {
    const onHash = () => setSample(isSample());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  return sample ? <App /> : <ReviewApp />;
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Root />
  </React.StrictMode>,
);
