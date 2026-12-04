// File: ui/src/main.tsx
// Purpose: Mounts the React application, loads the token stylesheet and provides the browser router. No code here
// touches a network resource other than the two loopback APIs.

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router";

import { App } from "@/App";
import "@/styles/index.css";

const container = document.getElementById("root");
if (container === null) {
  throw new Error("The page has no #root element to mount the console into");
}

createRoot(container).render(
  <StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </StrictMode>,
);
