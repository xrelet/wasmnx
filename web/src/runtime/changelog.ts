export interface ChangelogEntry {
  readonly title: string;
  readonly changes: readonly string[];
}

// Newest first. Rename the first entry to its version when that version is released.
export const CHANGELOG: readonly ChangelogEntry[] = [
  {
    title: 'Next',
    changes: [
      'Game settings show every version found in your Game Folder and let you pick which one starts.',
      'A game and its update can be saved as one smaller file, right in the browser.',
      'You are told when an update is missing its game.',
      'Splatoon 3 lights its characters and world correctly.',
      'Cave Story+ shows its graphics in WebGL2 mode.',
      'Games no longer get stuck while playing videos.',
    ],
  },
  {
    title: '0.2.1',
    changes: [
      'Room connections recover on their own when you switch between Wi-Fi and mobile data.',
      'The room panel shows players who are still connecting, and says when a network blocks the connection.',
      'Games and the Home Menu no longer stop with a "JSPI stack scan failed" error on iPhone, iPad and Safari.',
      'Splatoon 3 shows its 3D scenes instead of a black screen.',
      'More accurate graphics in games with complex effects.',
    ],
  },
  {
    title: '0.2.0',
    changes: [
      'Controls has a new dashboard with input source, console mode, controller type, button mapping, motion controls, and HD rumble.',
      'Joy-Con and Pro Controllers can connect directly through WebHID, and each controller is its own player.',
      'Every settings page opens on top of a running game.',
      'Each game can have its own CPU cores, console mode, and controls.',
      'Local wireless play works between browsers, with room chat and self-hosted room servers. Turn it on in Experimental.',
      'Room chat messages can appear over the game with a soft click, and you are told when a friend comes online.',
      'Players in a room see each other\'s picture and game, also in the friend list of the Home Menu.',
      'Miis you make in the Mii Editor are saved, and you can send them to other players in your room.',
      'Switch controllers used directly reconnect on their own when they stop responding.',
      'Touch controls and a fullscreen play mode for phones and tablets.',
      'Shaders are kept between runs, so scenes you have played before load with less stutter.',
      'Games run faster and take more memory only when they need it.',
      'Games run at the frame rate they ask for on any display.',
      'Many fixes for textures, shadows, videos, music, and games that used to crash at launch.',
      'The Inspector is off by default. Turn it on in Console Settings.',
    ],
  },
  {
    title: '0.1.0',
    changes: ['First release.'],
  },
];
