import { render } from 'preact';
import { registerPwaServiceWorker } from './runtime/storage_persistence';
import { App } from './ui/App';
import { blockPinchZoom } from './ui/immersive';

registerPwaServiceWorker();
blockPinchZoom();

const root = document.getElementById('app');
if (!root) {
  throw new Error('Missing #app root element.');
}

render(<App />, root);
