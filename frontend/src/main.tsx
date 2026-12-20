// React entry point: mounts <App/> in StrictMode and loads global styles
// (Tailwind theme + React Flow stylesheet) once for the whole application.

import React from 'react';
import { createRoot } from 'react-dom/client';
import '@xyflow/react/dist/style.css';
import './index.css';
import App from './App';

createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
