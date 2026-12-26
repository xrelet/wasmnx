export interface ChangelogEntry {
  readonly title: string;
  readonly changes: readonly string[];
}

// Newest first. Rename the first entry to its version when that version is released.
export const CHANGELOG: readonly ChangelogEntry[] = [
  {
    title: 'Next version',
    changes: [
      'Shadows in Mario Kart 8 Deluxe and other games look right on iPhone and other phones.',
      'Phones and Low-End mode use less memory for textures, most of all while a race or level loads.',
    ],
  },
  {
    title: '0.3.3',
    changes: [
      'Phones only keep the parts of a game that it uses in memory. The second start of a game needs the least.',
      'System Settings in the Home Menu shows the right WasmNX version.',
    ],
  },
  {
    title: '0.3.2',
    changes: [
      'Mario Kart 8 Deluxe no longer shows pink characters and karts on iPhone and other phones.',
      'Fixed a rare problem that could make a game freeze when several of its threads used new memory at once.',
      'Games free some memory after preparing their graphics.',
    ],
  },
  {
    title: '0.3.1',
    changes: [
      'Mario Kart 8 Deluxe and other large games need much less memory, which helps most on phones.',
      'Phones that left many game textures black now show them.',
      'The Home Menu and Quick Settings use less memory next to a running game.',
    ],
  },
  {
    title: '0.3.0',
    changes: [
      'Game settings show every version found in your Game Folder and let you pick which one starts.',
      'A game and its update can be saved as one smaller file, right in the browser.',
      'You are told when an update is missing its game.',
      'Aim with the mouse by clicking the running game. Splatoon 2 and 3 have a ready-made mouse and keyboard layout.',
      'Each controller is reported to games as what it is, and a pair of Joy-Con can be split between two players.',
      'Phone motion controls point the right way in every browser.',
      'Splatoon 3 shows its ink, missing objects, and button text, and lights its characters and world correctly.',
      'Mario Kart 8 Deluxe and other demanding games run faster on processors with six or more cores.',
      'Games and firmware use less memory.',
      'Games no longer get stuck on videos or while loading.',
      'Cave Story+ shows its graphics in WebGL2 mode.',
      'Touch controls can be dragged where you want them, separately for portrait and landscape.',
      'In landscape, the picture can shrink to stay clear of the touch controls.',
      'Dragging touch controls no longer selects text on iPhone and iPad.',
      'The page no longer zooms in when you edit a name or pinch the screen.',
      'Text has the same size everywhere on phones.',
      'Play mode and the bars use the space around the notch or Dynamic Island.',
      'The top bar, library and game picture fit phone screens better.',
      'The iPhone and iPad home screen icon has proper spacing.',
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
